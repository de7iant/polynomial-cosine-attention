python prepare_data.py --vocab-size 4096

python train.py --model vanilla --compile --mode fp16 --max-steps 6000
python eval_and_generate.py --ckpt checkpoints/vanilla_5_8_fp16.pt --compile

python train.py --model linear --compile --mode fp16 --max-steps 6000 --n-head 5 --n-kv-head 5 --qk-head-dim 8 --degree 8
python eval_and_generate.py --ckpt checkpoints/linear_5_8_fp16.pt --compile

python train.py --model linear --compile --mode fp16 --max-steps 6000 --n-head 10 --n-kv-head 2 --qk-head-dim 8 --degree 8
python eval_and_generate.py --ckpt checkpoints/linear_2_8_fp16.pt --compile

python train.py --model linear --compile --mode fp16 --max-steps 6000 --n-head 5 --n-kv-head 5 --qk-head-dim 16 --degree 16
python eval_and_generate.py --ckpt checkpoints/linear_5_16_fp16.pt --compile

python verify_parity.py

python benchmark_inference.py