import time
import os
import datetime
import ast
import torch
import wandb

from .src.models_vit_group_segmentation import vit_large_patch16
from .train_utils import train_one_epoch, evaluate, create_lr_scheduler, init_distributed_mode, save_on_master, mkdir
from .TUM_128_dropbands import SegDataset
import argparse
import util.misc as misc
import util.lr_decay as lrd
from util.pos_embed import interpolate_pos_embed
from util.lora import QkvWithLoRA
from functools import partial

lora_rank = 32
lora_alpha = 1.0


def create_model(nb_classes, weight_path, pretrain=False):
    model = vit_large_patch16(
            patch_size=8, img_size=128, in_chans=10,
            channel_groups=[[0, 1, 2, 6], [3, 4, 5, 7], [8, 9]],
            num_classes=nb_classes, drop_path_rate=0.1, global_pool=True,
        )

    if pretrain:
        checkpoint = torch.load(weight_path, map_location='cpu')
        print("Load pre-trained checkpoint from: %s" % weight_path)
        checkpoint_model = checkpoint['model']
        state_dict = model.state_dict()
        for k in ['pos_embed', 'patch_embed.proj.weight', 'patch_embed.proj.bias', 'head.weight', 'head.bias','pos_embed_spatial']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]
        interpolate_pos_embed(model, checkpoint_model)
        msg = model.load_state_dict(checkpoint_model, strict=False)
        print(msg)
    return model

def main(args):
    misc.init_distributed_mode(args)
    print(args)

    device = torch.device(args.device)
    batch_size = args.batch_size
    num_classes = args.num_classes + 1
    pretrain_path = args.pretrain_path
    warmup_epochs = args.warmup_epochs
    results_file = "vit_random.txt"

    data_root = args.data_path
    # check data root
    train_dataset = SegDataset(args.data_path, txt_name="train.txt", training=True, data_name="BigEarthNet")
    val_dataset = SegDataset(args.data_path, txt_name="val.txt", training=False, data_name="BigEarthNet")

    print("Creating data loaders")
    if args.distributed:
        global_rank = misc.get_rank()
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
        test_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset)
    else:
        train_sampler = torch.utils.data.RandomSampler(train_dataset)
        test_sampler = torch.utils.data.SequentialSampler(val_dataset)

    train_data_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size,
        # prefetch_factor=0,
        sampler=train_sampler, num_workers=args.workers,
        collate_fn=train_dataset.collate_fn, drop_last=True)

    val_data_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=1,
        sampler=test_sampler, num_workers=args.workers,

        collate_fn=train_dataset.collate_fn)

    print("Creating model")
    model = create_model(nb_classes=num_classes, weight_path=pretrain_path, pretrain=True)

    # Define the LoRA adapter
    assign_lora = partial(QkvWithLoRA, rank=lora_rank, alpha=lora_alpha)

    # Freeze all parameters initially
    for param in model.parameters():
        param.requires_grad = False

    # Iterate through the blocks in the model
    for i, block in enumerate(model.blocks):
        if i == len(model.blocks) - 1:  # For the last block
            # Enable full parameter fine-tuning
            for param in block.parameters():
                param.requires_grad = True
        else:
            # For earlier blocks, apply LoRA to self-attention qkv
            block.attn.qkv = assign_lora(block.attn.qkv)
            
            # Enable fine-tuning for LoRA parameters
            for param in block.attn.qkv.lora_q.parameters():
                param.requires_grad = True
            for param in block.attn.qkv.lora_v.parameters():
                param.requires_grad = True
            
            # Enable fine-tuning for norm1 and norm2
            for param in block.norm1.parameters():
                param.requires_grad = True
            for param in block.norm2.parameters():
                param.requires_grad = True

    # Enable fine-tuning for the classifier layer
    decoder_components = [
        model.decoder,
        model.cls_seg,
        model.conv0,
        model.conv1,
        model.conv2,
        model.conv3]

    for component in decoder_components:
        for param in component.parameters():
            param.requires_grad = True

    model.to(device)

    if args.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module

    params_to_optimize = [p for p in model_without_ddp.parameters() if p.requires_grad]

    print("Model = %s" % str(model_without_ddp))
    print('number of params (M): %.2f' % (n_parameters / 1.e6))

    special_layers_params = set()
    special_layers = [
        model_without_ddp.fc,
        model_without_ddp.conv0,
        model_without_ddp.conv1,
        model_without_ddp.conv2,
        model_without_ddp.conv3,
        model_without_ddp.decoder,
        model_without_ddp.cls_seg,
    ]
    for layer in special_layers:
        for param in layer.parameters():
            special_layers_params.add(param)
    
    general_params = [p for p in model_without_ddp.parameters() if p.requires_grad and p not in special_layers_params]
    
    new_layers_params = [
        {"params": model_without_ddp.fc.parameters(), "lr": args.lr * 10},
        {"params": model_without_ddp.conv0.parameters(), "lr": args.lr * 10},
        {"params": model_without_ddp.conv1.parameters(), "lr": args.lr * 10},
        {"params": model_without_ddp.conv2.parameters(), "lr": args.lr * 10},
        {"params": model_without_ddp.conv3.parameters(), "lr": args.lr * 10},
        {"params": model_without_ddp.decoder.parameters(), "lr": args.lr * 10},
        {"params": model_without_ddp.cls_seg.parameters(), "lr": args.lr * 10}
    ]
    
    optimizer = torch.optim.AdamW([
        {'params': general_params, 'lr': args.lr},  
        *new_layers_params
    ], weight_decay=1e-5)

    scaler = torch.cuda.amp.GradScaler() if args.amp else None
    lr_scheduler = create_lr_scheduler(optimizer, len(train_data_loader), args.epochs, warmup=True,
                                       warmup_epochs=warmup_epochs)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')  
        model_without_ddp.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        args.start_epoch = checkpoint['epoch'] + 1
        if args.amp:
            scaler.load_state_dict(checkpoint["scaler"])

    if args.test_only:
        confmat = evaluate(model, val_data_loader, device=device, num_classes=num_classes)
        val_info = str(confmat)
        print(val_info)
        return

    best_dice = 0.
    print("Start training")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            train_sampler.set_epoch(epoch)
        mean_loss, lr = train_one_epoch(model, optimizer, train_data_loader, device, epoch,
                                        lr_scheduler=lr_scheduler, print_freq=args.print_freq, scaler=scaler)

        if args.rank in [-1, 0]:  # 
            wandb.log({"epoch": epoch, "train_loss": mean_loss, "learning_rate": lr})

        confmat = evaluate(model, val_data_loader, device=device, num_classes=num_classes)
        val_info = str(confmat)
        print(val_info)

        val_metrics = {}
        for line in val_info.split("\n"):
            if ": " in line:
                key, value = line.split(": ")
                try:
                    value_list = ast.literal_eval(value.strip())
                    if isinstance(value_list, list):
                        val_metrics[key.strip()] = [float(v) for v in value_list]
                except ValueError:
                    print(f"Error converting value: {value}")
        
        oa = val_metrics.get("OA", [0])[0]  
        mean_iou = val_metrics.get("mean IoU", [0])[0]  
        
        if args.rank in [-1, 0]:  
            wandb.log({"epoch": epoch, "OA": oa, "mean_IoU": mean_iou})

        if args.rank in [-1, 0]:
            # write into txt
            with open(results_file, "a") as f:
                train_info = f"[epoch: {epoch}]\n" \
                             f"train_loss: {mean_loss:.4f}\n" \
                             f"lr: {lr:.8f}\n"
                f.write(train_info + val_info + "\n\n")

        if args.output_dir:
            save_file = {'model': model_without_ddp.state_dict(),
                         'optimizer': optimizer.state_dict(),
                         'lr_scheduler': lr_scheduler.state_dict(),
                         'args': args,
                         'epoch': epoch}
            if args.amp:
                save_file["scaler"] = scaler.state_dict()

            if args.save_best is True:
                save_on_master(save_file,
                               os.path.join(args.output_dir, 'best_model.pth'))
            else:
                save_on_master(save_file,
                               os.path.join(args.output_dir, 'model_multi_{}.pth'.format(epoch)))

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == "__main__":


    parser = argparse.ArgumentParser(
        description=__doc__)

    parser.add_argument('--data_path', default="seg_task/TUM_128", help='dataset')
    parser.add_argument('--device', default='cuda', help='device')
    parser.add_argument('--num_classes', default=12, type=int, help='num_classes')
    parser.add_argument('-b', '--batch_size', default=2, type=int,
                        help='images per gpu, the total batch size is $NGPU x batch_size')
    parser.add_argument('--start_epoch', default=0, type=int, help='start epoch')
    parser.add_argument("--pretrain_path", default="path/to/pretrained_checkpoint.pth")
    parser.add_argument("--warmup_epochs", default=15,type=int)
    parser.add_argument('--epochs', default=250, type=int, metavar='N',
                        help='number of total epochs to run')
    parser.add_argument('--sync_bn', type=bool, default=False, help='whether using SyncBatchNorm')
    parser.add_argument('-j', '--workers', default=32, type=int, metavar='N',
                        help='number of data loading workers (default: 4)')
    parser.add_argument('--lr', default=0.0001, type=float,
                        help='initial learning rate')
    parser.add_argument('--wd', '--weight_decay', default=1e-5, type=float,
                        metavar='W', help='weight decay (default: 1e-4)',
                        dest='weight_`decay')
    parser.add_argument('--save_best', default=False, type=bool, help='only save best weights')
    parser.add_argument('--print_freq', default=50, type=int, help='print frequency')
    parser.add_argument('--output_dir', default='./multi_train/', help='path where to save')
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument(
        "--test-only",
        dest="test_only",
        help="Only test the model",
        action="store_true",
    )

    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--dist_on_itp', action='store_true')
    # Mixed precision training parameters
    parser.add_argument("--amp", default=False, type=bool,
                        help="Use torch.cuda.amp for mixed precision training")
    args = parser.parse_args()
    if args.output_dir:
        mkdir(args.output_dir)

    main(args)


 # torchrun --nproc_per_node=2 --master_port=25643 train_multi_GPU_multimae_lora.py 
 # python -m seg_task.train_multi_GPU_multimae_lora
 # torchrun --nproc_per_node=2 --master_port=25643 -m seg_task.train_multi_GPU_multimae_lora



