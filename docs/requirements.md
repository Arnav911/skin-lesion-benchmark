# Complete requirements

## 1. Access and accounts
- [ ] ISIC Archive account (BCN20000, ISIC 2020 metadata)
- [ ] Kaggle account + API token (ISIC 2020 resized copies; Kaggle GPU)
- [ ] Google account for Colab (Pro optional)
- [ ] Stanford AIMI request for DDI (approval can take days — request first)
- [ ] Harvard Dataverse (HAM10000), Mendeley Data (PAD-UFES-20) — open download
- [ ] GitHub repo (private until release); OSF account for protocol preregistration
- [ ] Optional: Weights & Biases account

## 2. Software (Mac)
- Python 3.10+ (Homebrew python@3.11 recommended), git, VS Code/Cursor
- Python packages: see requirements.txt (torch, torchvision, timm, opencv, imagehash, scikit-learn, scipy, statsmodels, captum, grad-cam, pandas, matplotlib, tensorboard, pyyaml)
- LaTeX: Overleaf (no local install needed)

## 3. Hardware / compute
- Mac (Apple Silicon, MPS): coding, audits, hashing, small runs, statistics
- GPU (T4 / RTX 3060 12 GB or better; Colab/Kaggle): linear-probe sweep for all models, fine-tune a subset
- Storage: 50–100 GB free (use resized ISIC 2020); external SSD if the Mac is short
- RAM: 16 GB+

## 4. Decisions to lock before training (week 1–2)
- Exact cohort list (≥ 4) after licences are confirmed
- Label mapping per cohort → malignant vs benign (and melanoma-vs-rest)
- Group key per cohort (patient_id vs lesion_id) and fallback rule
- Model list (2 CNNs, 1–2 transformers, logistic-regression baseline) and input size 224
- Duplicate thresholds (perceptual-hash distance, embedding cosine similarity)
- Threshold rule (max sensitivity at specificity ≥ 0.80) and ECE binning
- Preregister the frozen protocol on OSF

## 5. Deliverables by checkpoint
- W4: audited data, contamination lists, cleaned grouped splits
- W8: baseline + first models under nested grouped CV (go / no-go)
- W12: all results E1–E7
- W16: manuscript + code release, submitted before 31 March 2027
