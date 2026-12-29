from torchvision import transforms
from PIL import Image


def convert_to_rgb(image):
    return image.convert("RGB")


def get_preprocessing(image_size=224, train=False):

    steps = [
        transforms.Lambda(convert_to_rgb),
        transforms.Resize((image_size, image_size))
    ]

    if train:
        steps.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2
            )
        ])

    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    if train:
        steps.append(
            transforms.RandomErasing(p=0.2)
        )

    return transforms.Compose(steps)


if __name__ == "__main__":
    image = Image.new("RGB", (640, 480))

    train_transform = get_preprocessing(train=True)
    val_transform = get_preprocessing(train=False)

    print("Training shape:", train_transform(image).shape)
    print("Validation shape:", val_transform(image).shape)