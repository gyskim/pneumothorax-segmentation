# src/config.py

class Config:
    # Training knobs
    seed = 42
    img_size = 512
    batch_size = 16
    num_workers = 2
    valid_every = 1
    freeze_epochs = 0
    ft_epochs = 40
    use_amp = True
    progress = True
    accum_steps = 1
    use_annealed_sampler = False
    wrs_pos_ratio = 0.26

    # Data
    train_csv = "./pneumothorax_segmentation/data/stage_1/siim-acr-pneumothorax/stage_1_train_images.csv"
    test_csv  = "./pneumothorax_segmentation/data/stage_1/siim-acr-pneumothorax/stage_1_test_images.csv"
    img_dir   = "./pneumothorax_segmentation/data/stage_1/siim-acr-pneumothorax/png_images"
    mask_dir  = "./pneumothorax_segmentation/data/stage_1/siim-acr-pneumothorax/png_masks"
    dcm_dir = "./pneumothorax_segmentation/data/stage_2/stage_2_images"

    # Model
    model = "resnet34_unet"
    use_pretrain = True
    safe_decoder = True
    in_channels = 1
    out_channels = 1
    finetune_unfreeze_enc = False # False to keep the encoder frozen

    # Optimiser
    class Optim:
        name = "adamw"
        lr_enc = 3.0e-5
        lr_dec = 3.0e-4
        weight_decay = 1.0e-4

    # Scheduler
    class Scheduler:
        name = "cosine_warmup"
        eta_min = 1.0e-6
        anneal_r = {
            "frozen":   (0.45, 0.30), # (start_r, end_r) during the frozen phase
            "finetune": (0.30, 0.22), # (start_r, end_r) during the finetune phase
            "epoch_size": 0.7, # None -> full dataset per epoch; or int (count); or float in (0,1] as fraction; e.g. 0.6 for 60% of train set, or 1200
        }

    # Checkpointing & logs
    out_dir = "./pneumothorax_segmentation/runs/resnet34_weighted"
    early_stop_patience = 8 # 20% of 40 epochs
    save_best_metric = "val_dice" # options: "val_best_dice", "val_dice", "val_loss"
