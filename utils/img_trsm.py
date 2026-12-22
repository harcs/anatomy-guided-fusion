import torch
from PIL import Image, ImageOps

class PadResizeGrayscaleToTensor:
    def __init__(self, image_size, horizontal_flip_prob=0.0):
        self.image_size = image_size
        self.horizontal_flip_prob = horizontal_flip_prob

    def __call__(self, img, landmarks):
        img = img.convert("L")
        landmarks = landmarks.clone()

        orig_w, orig_h = img.size
        do_flip = self.horizontal_flip_prob > 0.0 and torch.rand(1).item() < self.horizontal_flip_prob
        if do_flip:
            img = ImageOps.mirror(img)
            landmarks[:, 0] = (orig_w - 1) - landmarks[:, 0]

        scale = min(self.image_size / orig_w, self.image_size / orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        landmarks[:, 0] *= scale
        landmarks[:, 1] *= scale

        pad_w = self.image_size - new_w
        pad_h = self.image_size - new_h
        padding = (
            pad_w // 2,
            pad_h // 2,
            pad_w - (pad_w // 2),
            pad_h - (pad_h // 2),
        )
        img = ImageOps.expand(img, border=padding, fill=0)
        landmarks[:, 0] += padding[0]
        landmarks[:, 1] += padding[1]

        img = torch.ByteTensor(torch.ByteStorage.from_buffer(img.tobytes()))
        img = img.view(self.image_size, self.image_size).unsqueeze(0).float()
        return img / 255.0, landmarks