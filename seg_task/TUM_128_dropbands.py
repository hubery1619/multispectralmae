import os
import torch
import numpy as np
import torch.utils.data as data
from PIL import Image
import skimage.io as io
from imgaug import augmenters as iaa

mean_std_dict = {
    'BigEarthNet': ['BigEarthNet',
 [1370.19151926, 1184.3824625, 1120.77120066, 1136.26026392,
          1263.73947144, 1645.40315151, 1846.87040806, 1762.59530783,
            1972.62420416, 582.72633433],
 [633.15169573, 650.2842772, 712.12507725, 965.23119807,
            948.9819932, 1108.06650639, 1258.36394548, 1233.1492281,
           1364.38688993, 472.37967789],
                    '.tif']
}

class SegDataset(data.Dataset):
    def __init__(self, image_root, txt_name: str = "train.txt", training=False, data_name="BigEarthNet"):
        super(SegDataset, self).__init__()
        mode = txt_name.split(".")[0]
        assert os.path.exists(image_root), "path '{}' does not exist.".format(image_root)
        image_dir = os.path.join(image_root, mode, 'img')
        mask_dir = os.path.join(image_root, mode, 'label')

        txt_path = os.path.join(image_root, "dataset", txt_name)
        assert os.path.exists(txt_path), "file '{}' does not exist.".format(txt_path)
        with open(os.path.join(txt_path), "r") as f:
            file_names = [x.strip() for x in f.readlines() if len(x.strip()) > 0]

        self.training = training
        self.images = [os.path.join(image_dir, x + ".tif") for x in file_names]
        self.masks = [os.path.join(mask_dir, x + ".tif") for x in file_names]
        assert (len(self.images) == len(self.masks))
        self.name, self.mean, self.std, self.shuffix = mean_std_dict[data_name]
        self.transform = iaa.Sequential([
            iaa.Rot90([0, 1, 2, 3]),
            iaa.VerticalFlip(p=0.5),
            iaa.HorizontalFlip(p=0.5),
        ])

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is the image segmentation.
        """

        img = open_image(self.images[index])
        target = np.array(Image.open(self.masks[index]).convert("P"))
        target[target == 21] = 1
        target[target == 22] = 2
        target[target == 23] = 3
        target[target == 31] = 4
        target[target == 32] = 6
        target[target == 33] = 7
        target[target == 41] = 8
        target[target == 13] = 9
        target[target == 14] = 10


        if self.training:
            img, target = self.transform(image=img, segmentation_maps=np.stack(
                (target[np.newaxis, :, :], target[np.newaxis, :, :]), axis=-1))
            target = target[0, :, :, 0]
        kid = (img - img.min(axis=(0, 1), keepdims=True))
        mom = (img.max(axis=(0, 1), keepdims=True) - img.min(axis=(0, 1), keepdims=True))
        img = kid / (mom + 1e-9)
        img, target = torch.tensor(img.copy()).permute(2, 0, 1), torch.tensor(target.copy()).long()

        return img, target

    def __len__(self):
        return len(self.images)

    @staticmethod
    def collate_fn(batch):
        images, targets = list(zip(*batch))
        batched_imgs = cat_list(images, fill_value=0)
        batched_targets = cat_list(targets, fill_value=255)
        return batched_imgs, batched_targets


def cat_list(images, fill_value=0):
    max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
    batch_shape = (len(images),) + max_size
    batched_imgs = images[0].new(*batch_shape).fill_(fill_value)
    for img, pad_img in zip(images, batched_imgs):
        pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
    return batched_imgs


def open_image(img_path):
    img = io.imread(img_path)

    return img.astype(np.float32)

