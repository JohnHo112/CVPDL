import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from dataloader import train_dataloader
from forward_process import Diffusion
from model import UNet

device = "cuda" if torch.cuda.is_available() else "cpu"

def train():
    dataloader = train_dataloader("mnist", batch_size=16)
    model = UNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    mse = nn.MSELoss()
    
    # tensorboard
    writer = SummaryWriter(log_dir="runs/mnist_ddpm")

    diffusion = Diffusion(device=device)

    epochs = 50
    global_step = 0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
        
        for imgs in progress_bar:
            imgs = imgs.to(device)
            b = imgs.shape[0]

            # random pick time steps
            t = torch.randint(0, diffusion.timesteps, (b,), device=device).long()
            noise = torch.randn_like(imgs)

            # sample noise
            x_t = diffusion.q_sample(imgs, t, noise)

            # predict noise
            pred_noise = model(x_t, t)
            loss = mse(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.6f}"})
            writer.add_scalar("Loss/train_step", loss.item(), global_step)  # record step loss
            global_step += 1

        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{epochs}]  Avg Loss: {avg_loss:.6f}")
        writer.add_scalar("Loss/train_epoch_avg", avg_loss, epoch + 1)  # record epoch avg loss
    
    # close tensorboard
    writer.close()

    # save model
    torch.save(model.state_dict(), "model.pth")
    print("Model saved to model.pth")

if __name__ == "__main__":
    train()
