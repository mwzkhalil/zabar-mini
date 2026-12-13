# Zabar Mini

A small Urdu diacritizer that runs offline on CPU. It adds marks to text and leaves the base letters unchanged. 159,824 neural parameters plus word-level pronunciation priors. Research prototype.

```bash
pip install git+https://github.com/mwzkhalil/zabar-mini
python -m zabar --text "پاکستان میں تعلیم اور تحقیق کے نئے مواقع پیدا ہو رہے ہیں۔" --mode reading
```

```
پَاکِسْتَان میں تَعْلِیم اَور تَحْقِیق کے نَئے مَواقِع پَیدا ہو رَہے ہَیں۔
```

```python
from zabar import Zabar

model = Zabar()
print(model("اردو زبان", mode="reading"))
```

Model files are downloaded from [Hugging Face](https://huggingface.co/mahwizzzz/Zabar-Mini) on first use.

## Modes

| Mode | Use |
| --- | --- |
| `full` (default) | Dense marking with frequent jazm |
| `careful` | Fewer, higher-confidence marks |
| `reading` | Lighter everyday marking |
| `vowels` | Zabar, zer and pesh only |
| `prose` | Experimental, may over-mark |

## How it works

```mermaid
flowchart LR
    A[Urdu text] --> B[Character features]
    B --> C[Dilated CNN tagger]
    C --> D[Lexical priors]
    D --> E[Marking style]
    E --> F[Marked text]
```

## Results

![Marking styles](paper/figures/styles.png)

![Component contribution](paper/figures/ablation.png)

![Accuracy by word familiarity](paper/figures/familiarity.png)

![Training curve](paper/figures/training.png)

The dense test has 34,441 letters. Editorial recall covers 6,120 written short vowels and does not measure precision. Decoding was refined after initial test results had been seen, so treat the figures as exploratory.

## Repository

| Path | Contents |
| --- | --- |
| `zabar/` | Inference package and tests |
| `training/` | Data preparation, training, export, evaluation |
| `web/` | Offline browser build |
| `paper/` | Paper and figures |

## Limitations

- Unfamiliar words are much harder: 27.93% word accuracy when neither word table matches.
- Names, borrowed words, homographs and izafat need human review.
- Existing marks are kept, even when wrong.

## Training

See [training/README.md](training/README.md).

## Data

- Ali and Hussain, [Automatic Diacritization for Urdu](https://github.com/abbasrazaali/Automatic-Urdu-Diacritization), CLT 2010.
- [Maḵẖzan](https://github.com/zeerakahmed/makhzan), Zeerak Ahmed and contributors. Raw text is not redistributed here.

## License

Code is released under the MIT License. The license does not cover the model files or the training data. No clear redistribution license was identified for the Ali and Hussain resources, and the model priors are derived from them. Obtain rights clarification before redistribution or commercial use.
