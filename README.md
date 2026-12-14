# Grid-Level-Pavement-Distress-Detection
This repository accompanies the manuscript entitled
"Grid-Level Pavement Distress Detection Using Composite
Prompting-Enhanced Vision-Language Models".

## 1. Repository Overview
The repository provides Python implementations of the
composite prompting framework for grid-level pavement
distress detection using vision-language models (VLMs).
The target distress classes include potholes, strip
patching, and longitudinal cracking.

## 2. Repository Contents
| File | Description |
| --- | --- |
| subset1-1×1.py | Subset 1, 1×1 window |
| subset1-context.py | Subset 1, 3×3 and 5×5 windows |
| subset2-1×1.py | Subset 2, 1×1 window |
| subset2-context.py | Subset 2, 3×3 and 5×5 windows |
| subset3-1×1.py | Subset 3, 1×1 window |
| subset3-context.py | Subset 3, 3×3 and 5×5 windows |

The scripts include:
- Task instructions and distress-specific domain knowledge
- Sequential chain-of-thought (CoT) prompting
- Multimodal exemplar construction
- Batch image processing and VLM invocation
- JSON extraction and prediction normalization
- Performance metric calculation

## 3. Model Information
The two VLM service endpoints were provided by Hakimi API:
- VLM1: [福利]gemini-3.5-flash
- VLM2: [福利]gemini-3.8-flash
These are the original identifiers provided by the
third-party API platform.

## 4. Dependencies
Install the required Python packages:
```bash
pip install openai pandas openpyxl
```

## 5. Usage
Before running the scripts:
1. Set the environment variable `VLM_API_KEY`.
2. Configure the image folders and Excel label file paths.
3. Select the model and prompting configuration.
4. Run the corresponding Python script.
For the 3×3 and 5×5 context-window settings, the central
1×1 target grid should be marked by a red rectangular
box in each input image.
The surrounding regions provide contextual information,
while the predicted labels correspond exclusively to
the central target grid.

## 6. Code and Data Availability
The repository provides six English-language Python scripts covering the three subsets under different context-window settings.
The datasets are available from the authors upon request.
