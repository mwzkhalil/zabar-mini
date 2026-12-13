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

| Part | License |
|---|---|
| Code (`zabar/`, `training/`, `web/` sources) | [MIT](LICENSE) |
| Model files (`zabar.onnx`, `weights.safetensors`, `priors.json`, `Zabar_Mini.html`, `zabar.wasm`) | [Zabar Mini Model License](LICENSE-MODEL): non-commercial research use, citation required |
| Training data | Not covered. Owned by the original authors. |

Under the model license:

- **Citation is required.** Any publication that uses the model or its outputs must cite the paper below. Any software, demo or service that uses it must credit "Zabar Mini by Muhammad Mahwiz Khalil".
- **No commercial use** without written permission from the author.
- **Redistribution** must keep this license, `CITATION.cff` and all notices, and derivatives must use the same terms.
- Derivatives may not be called "Zabar" or "Zabar Mini"; call them "based on Zabar Mini".

No clear redistribution license was identified for the Ali and Hussain resources, and the model priors are derived from them. The model license grants rights only in the author's own work. Obtain rights clarification from the data owners before redistribution or commercial use.

## Citation

If you use Zabar Mini, cite:

```bibtex
@article{khalil2026zabarmini,
  title  = {Zabar Mini: A Small Offline Urdu Diacritizer},
  author = {Khalil, Muhammad Mahwiz},
  year   = {2026},
  url    = {https://github.com/mwzkhalil/zabar-mini}
}
```

GitHub also shows this under "Cite this repository" via [`CITATION.cff`](CITATION.cff).
