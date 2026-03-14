import os
import torch
from torchvision.utils import save_image
from tqdm import tqdm
from model import UNet
from forward_process import Diffusion

device = "cuda" if torch.cuda.is_available() else "cpu"

@torch.no_grad()
def test():
    # load model
    model = UNet().to(device)
    model.load_state_dict(torch.load("model.pth", map_location=device))
    model.eval()

    diffusion = Diffusion(device=device)

    img_size = 28
    total_steps = diffusion.timesteps

    # Save diffusion process visualizations image
    num_samples = 8
    num_rows = 8
    step_interval = max(total_steps // (num_rows - 1), 1)

    x = torch.randn(num_samples, 3, img_size, img_size, device=device)
    save_stages = []

    for t in reversed(range(total_steps)):
        time = torch.full((num_samples,), t, device=device, dtype=torch.long)
        pred_noise = model(x, time)

        alpha = diffusion.alphas[t]
        alpha_bar = diffusion.alphas_cumprod[t]
        beta = diffusion.betas[t]

        noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
        x = (1 / torch.sqrt(alpha)) * (
            x - (beta / torch.sqrt(1 - alpha_bar)) * pred_noise
        ) + torch.sqrt(beta) * noise

        if t % step_interval == 0 or t == 0:
            save_stages.append(x.detach().clone())

    samples = torch.stack(save_stages)
    samples = (samples.clamp(-1, 1) + 1) / 2
    samples = samples.cpu()

    grid = torch.cat([row for row in samples], dim=0)
    save_image(grid, "diffusion_process.png", nrow=num_samples)
    print("Save diffusion process visualizations image: diffusion_process.png")

    # save 10000 generated images
    save_dir = "generated_image"
    os.makedirs(save_dir, exist_ok=True)

    num_images = 10000
    batch_size = 128
    img_counter = 1

    with tqdm(total=num_images, desc="Generating images") as pbar:
        while img_counter <= num_images:
            current_batch = min(batch_size, num_images - img_counter + 1)
            x = torch.randn(current_batch, 3, img_size, img_size, device=device)

            for t in reversed(range(total_steps)):
                time = torch.full((current_batch,), t, device=device, dtype=torch.long)
                pred_noise = model(x, time)

                alpha = diffusion.alphas[t]
                alpha_bar = diffusion.alphas_cumprod[t]
                beta = diffusion.betas[t]

                noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
                x = (1 / torch.sqrt(alpha)) * (
                    x - (beta / torch.sqrt(1 - alpha_bar)) * pred_noise
                ) + torch.sqrt(beta) * noise

            x = (x.clamp(-1, 1) + 1) / 2
            x = x.cpu()

            for i in range(current_batch):
                filename = f"{img_counter:05d}.png"
                path = os.path.join(save_dir, filename)
                save_image(x[i], path)
                img_counter += 1
                pbar.update(1)
                if img_counter > num_images:
                    break

    print(f"Generated {num_images} images in folder: {save_dir}")


if __name__ == "__main__":
    test()
