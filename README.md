# MedVLM: hallucination mitigation in AI-written ultrasound reports

Vision-language models hallucinate when they write medical reports. This project measures how
often that happens in thyroid ultrasound reports, and compares ways to reduce it.

> **Research only. Not for clinical use.** The system never approves, edits or sends a
> report by itself. A medical professional always makes the final decision.

## What counts as a hallucination here

| Type | Meaning | Flag |
| --- | --- | --- |
| Wrong finding | The report contradicts the image | `conflict` |
| Missing finding | The image shows it, the report leaves it out | `missing` |
| Unsupported finding | The report states it, but there is no reading to confirm it | `cannot tell` |

Counting missing findings follows Zhu et al. (2025), who group medical hallucinations into
consistency and completeness errors. They are harder to notice, because nothing on the page
looks wrong.

## How it works

1. **Draft.** A vision-language model writes a report from the ultrasound image.
2. **Read.** The report is split into facts for five features: composition, echogenicity,
   shape, margin and echogenic foci.
3. **Check.** A separate image model reads the same five features without seeing the report.
4. **Mitigate.** Differences become hallucination flags. The model gets one chance to revise
   its draft, and both versions are kept so the change can be measured.
5. **Decide.** A medical professional accepts or dismisses every flag.

## The experiment

The same model and images, with a different mitigation method each time:

| Setup | Mitigation |
| --- | --- |
| A | None |
| B | The model checks its own report |
| C | A separate image model checks the report, then the model revises |
| D | Fine-tuning that rewards correct reports over hallucinated ones |
| E | C and D together |
| Best case | The model is given the correct findings |

Main result: hallucinations per report in each setup, and how many correct findings the
mitigation damaged.

## Status

| Part | State |
| --- | --- |
| Fact reader and comparison, with tests | Done |
| Data loading and patient-level splits | Next |
| Report generation baselines | Planned |
| Image checker | Planned |
| Mitigation by checking and revising (B, C) | Planned |
| Mitigation by fine-tuning (D, E) | Planned |
| Demo with clinician sign-off | Planned |

**There are no model results yet.** Numbers will appear here only when the output files
behind them are saved and can be reproduced.

## Try it

```bash
git clone https://github.com/aashshahh/MedVLM-HallucinationAware
cd MedVLM-HallucinationAware
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pytest
python scripts/check_report.py \
  "Solid isoechoic nodule with smooth margin. No echogenic foci." \
  "Solid hypoechoic nodule, taller than wide, smooth margin. Punctate echogenic foci."
```

```
[conflict] echogenicity: report says 'isoechoic', source says 'hypoechoic'
[missing] shape: report says 'not mentioned', source says 'taller than wide'
[conflict] echogenic foci: report says 'none', source says 'punctate'
A medical professional must review this report and make the final decision.
```

The second text stands in for the image checker, which comes in a later step.

## Project structure

```
src/facts.py              reads a report into facts and compares two sets of facts
src/eval.py               BLEU, ROUGE and calibration error
scripts/check_report.py   compares two texts from the command line
tests/                    unit tests
data/README.md            where to get the data
```

## History

This began as a chest X-ray prototype, kept under the tag `v0-xray`. It had a simulated
Grad-CAM, a corrector that could delete true findings, and results with no saved output
files, so none of its numbers are repeated here. The tests cover the reading and scoring
mistakes found in it.

## References

- Gu et al. (2025), [MedVH](https://doi.org/10.1002/aisy.202500255)
- Zhu et al. (2025), [Can We Trust AI Doctors?](https://aclanthology.org/2025.findings-acl.350)
- Zhao et al. (2026), [KERM](https://arxiv.org/abs/2601.15745)
- Hartsock and Rasool (2024), [Vision-language models for medical report generation](https://doi.org/10.3389/frai.2024.1430984)

## License

MIT for the code. Each dataset has its own terms.
