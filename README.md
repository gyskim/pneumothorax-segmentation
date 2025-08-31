# Folder structure
```{plain}
pneumothorax_segmentation/
  data/
    stage_1/
    stage_2/
  src/
    __init__.py
    config.py
    data.py
    metrics.py        
    model.py       
    trainer.py
    utils.py
    infer_utils.py
  scripts/
    train.py          
    eval.py
    infer_dicom.py
  runs/
    resnet34_annealed/
    resnet34_weighted/
    txv_annealed/
    txv_weighted/
  requirements.txt
  README.md
  .gitignore
```
# How to setup
```{bash}
conda create -n <env> python=3.10
conda activate <env>
python -m pip install -r requirements.txt
```
# How to download datasets
```{bash}
cd <wd>

# Put `kaggle.json` in your home directory
mkdir -p ~/.kaggle
mv kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Install the Kaggle CLI
pip install kaggle
kaggle competitions list | head # test the connection

# The community dataset
mkdir -p ./data/stage_1
kaggle datasets download -d vbookshelf/pneumothorax-chest-xray-images-and-masks -p ./data/stage_1
unzip ./data/stage_1/*.zip -d ./data/stage_1

# The competition dataset
mkdir -p ./data/stage_2
kaggle competitions download -c siim-acr-pneumothorax-segmentation -p ./data/stage_2
unzip ./data/stage_2/*.zip -d ~/data/stage_2
```
# How to run
```{bash}
python -m script.train

# Internal evaluation
python -m script.eval \
  --arch 'txv_unet' | 'resnet34_unet \
  --ckpt ./runs/resnet34_annealed/best.pt \
  --out_csv ./runs/resnet34_annealed/eval_confusion.csv

python -m script.infer_png --ckpt ./runs/resnet34_annealed/best.pt --thr 0.8
python -m script.infer_dicom \
  --arch 'txv_unet' | 'resnet34_unet \
  --ckpt ./runs/resnet34_annealed/best.pt \
  --thr 0.8 \
  --out_csv ./runs/resnet34_annealed/submission.csv
  
kaggle competitions submit -c siim-acr-pneumothorax-segmentation -f ./runs/resnet34_annealed/submission.csv -m "Message"
```