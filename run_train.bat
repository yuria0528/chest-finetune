@echo off
set KMP_DUPLICATE_LIB_OK=TRUE
python src/train.py --freeze_epochs 3 --epochs 10 --batch_size 16
pause