# Smart Education Assistant

Simple third-year CS deep learning project.

The project uses one enhanced Q&A dataset and six different neural network models. Each model notebook is self-contained: it loads the dataset, preprocesses text, trains the model, evaluates it, and saves its own outputs.

## Folder Structure

```text
smart_education_assistant/
  data/
    full_dataset_enhanced_with_splits.csv
  notebooks/
    01_data_exploration.ipynb
    02_model_mlp.ipynb
    03_model_cnn.ipynb
    04_model_lstm.ipynb
    05_model_gru.ipynb
    06_model_bilstm.ipynb
    07_model_transformer.ipynb
    08_evaluation_comparison.ipynb
    09_demo_assistant.ipynb
  outputs/
    01_data_exploration/
    02_model_mlp/
    03_model_cnn/
    04_model_lstm/
    05_model_gru/
    06_model_bilstm/
    07_model_transformer/
    08_evaluation_comparison/
  report/
    project_report_outline.md
    presentation_outline.md
  requirements.txt
```

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## How To Run

Run notebooks in this order:

1. `01_data_exploration.ipynb`
2. `02_model_mlp.ipynb`
3. `03_model_cnn.ipynb`
4. `04_model_lstm.ipynb`
5. `05_model_gru.ipynb`
6. `06_model_bilstm.ipynb`
7. `07_model_transformer.ipynb`
8. `08_evaluation_comparison.ipynb`
9. `09_demo_assistant.ipynb`

Each model notebook saves:

- Trained subject model
- Trained difficulty model
- Metrics CSV
- Confusion matrices

Each notebook saves into its matching output folder. For example:

```text
02_model_mlp.ipynb -> outputs/02_model_mlp/
03_model_cnn.ipynb -> outputs/03_model_cnn/
```

The evaluation notebook reads model metrics from the model output folders and creates:

```text
outputs/08_evaluation_comparison/metrics_summary.csv
outputs/08_evaluation_comparison/model_comparison.png
```

The demo notebook uses the saved MLP model and vectorizer.

## Team Model Assignments

| Member | Notebook | Model |
|---|---|---|
| 1 | `02_model_mlp.ipynb` | MLP / Dense Neural Network |
| 2 | `03_model_cnn.ipynb` | CNN Text Classifier |
| 3 | `04_model_lstm.ipynb` | LSTM |
| 4 | `05_model_gru.ipynb` | GRU |
| 5 | `06_model_bilstm.ipynb` | BiLSTM |
| 6 | `07_model_transformer.ipynb` | Simple Transformer Encoder |

Keep the goal simple: clear implementation and fair comparison matter more than chasing the highest score.
