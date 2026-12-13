# Training

Run from the repository root.

```bash
pip install -e ".[train]"
git clone https://github.com/abbasrazaali/Automatic-Urdu-Diacritization.git aud
git -C aud checkout 13ebec19b8a9ae48cd3a9f6247b2c16c1aff4f50
git clone https://github.com/zeerakahmed/makhzan.git makh
git -C makh checkout 3ef63f32880944603007a3f69a176b1b32b446f0
mkdir -p data results
python training/prepare.py
python training/priors.py
python training/style.py
python training/ez.py
python training/rescore.py
python training/train.py --device cpu --threads 4 --seed 73 --steps 3200 --out newrun
python training/export.py newrun newmodel
python training/evaluate.py newmodel results/scores.json
```

To rebuild the browser app: `python web/build.py newmodel Zabar_Mini.html`.
