
import argparse
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from dataset import train_dataset, test_dataset
from text_utils import (
    tokenize, untokenize, PAD, BOS, EOS
)
from model import (
    build_cnn_backbone,
    ImageCaptioningModel
)


def prepare_batch(batch, word2idx, device):
    images, captions = batch

    # captions[0] contient la première légende
    # de chaque image du batch
    tokens = [
        tokenize(text, word2idx, max_length=20)
        for text in captions[0]
    ]

    caps = torch.tensor(
        tokens, dtype=torch.long, device=device
    )

    images = images.to(device, non_blocking=True)
    return images, caps


@torch.inference_mode()
def evaluate(model, loader, criterion,
             word2idx, device, limit=None):
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    for i, batch in enumerate(loader):
        if limit is not None and i >= limit:
            break

        images, caps = prepare_batch(
            batch, word2idx, device
        )

        outputs = model(images, caps[:, :-1])
        targets = caps[:, 1:]

        loss = criterion(
            outputs.reshape(-1, outputs.size(-1)),
            targets.reshape(-1)
        )

        count = (targets != PAD).sum().item()
        total_loss += loss.item() * count
        total_tokens += count

    return total_loss / max(total_tokens, 1)


@torch.inference_mode()
def generate_caption(model, image, idx2word,
                     device, max_length=20):
    model.eval()

    image = image.to(device)
    features = model.cnn(image)

    # On commence avec BOS
    token = torch.tensor(
        [[BOS]], dtype=torch.long, device=device
    )

    states = None
    generated = []

    for _ in range(max_length - 1):

        emb = model.embeddings(token)

        outputs, states = model.lstm(
            emb, features, init_states=states
        )

        logits = model.fc_out(outputs[:, -1, :])

        # Ne pas générer PAD ni BOS
        logits[:, PAD] = -1e9
        logits[:, BOS] = -1e9

        next_token = logits.argmax(dim=-1).item()

        if next_token == EOS:
            break

        generated.append(next_token)

        token = torch.tensor(
            [[next_token]],
            dtype=torch.long,
            device=device
        )

    return untokenize(
        generated + [EOS], idx2word
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke-test", action="store_true")

    args = parser.parse_args()

    torch.manual_seed(42)
    random.seed(42)

    if args.smoke_test:
        args.epochs = 1
        args.batch_size = 2
        args.workers = 0

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device :", device, flush=True)

    if not args.smoke_test and device.type != "cuda":
        raise RuntimeError(
            "Entraînement complet : GPU CUDA requis"
        )

    Path("logs").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)

    # Charger les embeddings déjà préparés
    data = torch.load(
        "checkpoints/text_data.pt",
        map_location="cpu",
        weights_only=True
    )

    word2idx = data["word2idx"]
    idx2word = data["idx2word"]

    embedding = nn.Embedding.from_pretrained(
        data["weights"],
        freeze=True,
        padding_idx=PAD
    )

    # Construire le modèle final
    cnn = build_cnn_backbone()

    model = ImageCaptioningModel(
        cnn_model=cnn,
        embedding_model=embedding,
        lstm_hidden_dim=256
    ).to(device)

    optimizer = torch.optim.Adam(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=0.001
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=PAD
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=5,
        gamma=0.1
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda")
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda")
    )

    log_dir = (
        "runs/tp5_smoke"
        if args.smoke_test
        else "runs/tp5_captioning"
    )

    writer = SummaryWriter(log_dir)

    # Toujours utiliser la même image pour
    # comparer les prédictions entre époques.
    sample_image, sample_captions = test_dataset[0]
    sample_image = sample_image.unsqueeze(0).to(device)
    sample_target = sample_captions[0]

    # Afficher l'image dans TensorBoard
    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    display_image = (
        sample_image[0].cpu() * std + mean
    ).clamp(0, 1)

    writer.add_image(
        "Sample/Image", display_image, 0
    )

    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(args.epochs):

        model.train()

        lr_used = optimizer.param_groups[0]["lr"]

        total_loss = 0.0
        total_tokens = 0

        for i, batch in enumerate(train_loader):

            if args.smoke_test and i >= 1:
                break

            optimizer.zero_grad(set_to_none=True)

            images, caps = prepare_batch(
                batch, word2idx, device
            )

            # Teacher forcing : entrée décalée
            outputs = model(images, caps[:, :-1])
            targets = caps[:, 1:]

            loss = criterion(
                outputs.reshape(-1, outputs.size(-1)),
                targets.reshape(-1)
            )

            loss.backward()

            # Protection contre exploding gradient
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=5.0
            )

            optimizer.step()

            count = (targets != PAD).sum().item()

            total_loss += loss.item() * count
            total_tokens += count

            global_step += 1

            writer.add_scalar(
                "Loss/Train_Step",
                loss.item(),
                global_step
            )

            if (i + 1) % 50 == 0:
                print(
                    f"Epoch {epoch+1} | "
                    f"Batch {i+1}/{len(train_loader)} | "
                    f"Loss {loss.item():.4f}",
                    flush=True
                )

        train_loss = total_loss / max(total_tokens, 1)

        val_loss = evaluate(
            model,
            test_loader,
            criterion,
            word2idx,
            device,
            limit=1 if args.smoke_test else None
        )

        writer.add_scalar(
            "Loss/Train", train_loss, epoch + 1
        )

        writer.add_scalar(
            "Loss/Validation", val_loss, epoch + 1
        )

        writer.add_scalar(
            "LR/Used", lr_used, epoch + 1
        )

        # Génération autonome, sans fournir
        # les vrais mots précédents.
        prediction = generate_caption(
            model, sample_image, idx2word, device
        )

        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print(f"Train Loss : {train_loss:.4f}")
        print(f"Val Loss   : {val_loss:.4f}")
        print(f"LR utilisé : {lr_used:.8f}")
        print(f"Prediction : {prediction}")
        print(f"Target     : {sample_target}", flush=True)

        writer.add_text(
            "Caption/Prediction",
            prediction if prediction else "[phrase vide]",
            epoch + 1
        )

        if args.smoke_test or epoch + 1 in (1, 10, 15):
            filename = (
                "smoke_preview.txt"
                if args.smoke_test
                else f"captions_epoch_{epoch+1:02d}.txt"
            )

            with open(
                Path("outputs") / filename,
                "w",
                encoding="utf-8"
            ) as f:
                f.write(f"Epoch: {epoch+1}\n")
                f.write(f"Prediction: {prediction}\n")
                f.write(f"Target: {sample_target}\n")

        # StepLR : une fois par époque
        scheduler.step()

        writer.add_scalar(
            "LR/Next",
            scheduler.get_last_lr()[0],
            epoch + 1
        )

        if not args.smoke_test:
            state = {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "val_loss": val_loss
            }

            torch.save(
                state, "checkpoints/last.pt"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    state, "checkpoints/best.pt"
                )

    writer.close()

    print("\nEntraînement terminé.", flush=True)


if __name__ == "__main__":
    main()
