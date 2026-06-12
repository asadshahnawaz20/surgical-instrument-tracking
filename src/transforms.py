import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transform(img_size, mean, std):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1,
                           rotate_limit=15, p=0.5),
        A.OneOf([
            A.RandomBrightnessContrast(0.3, 0.3, p=1.0),
            A.HueSaturationValue(10, 30, 20, p=1.0),
            A.CLAHE(clip_limit=4.0, p=1.0),
        ], p=0.7),
        A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.35,
                    alpha_coef=0.1, p=0.3),
        A.CoarseDropout(max_holes=6, max_height=40, max_width=40,
                        min_holes=1, min_height=10, min_width=10,
                        fill_value=[180, 30, 30], mask_fill_value=0, p=0.3),
        A.OneOf([
            A.MotionBlur(blur_limit=7, p=1.0),
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
        ], p=0.2),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ], additional_targets={'mask': 'mask'})


def get_val_transform(img_size, mean, std):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ], additional_targets={'mask': 'mask'})