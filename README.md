# Analyze Time Series Data Using Markov Transition Fields

This project demonstrates how to analyze time series data by encoding it into a Markov Transition Field (MTF). The script uses the Electricity Transformer Temperature (ETT) dataset to showcase the process.

## Project Description

The core idea is to convert a one-dimensional time series into a two-dimensional image (the MTF). This image represents the probability of transitioning from one value range to another over time. This technique allows for the application of image-based analysis and machine learning models (like CNNs) to time series data.

## Setup and Installation

### Prerequisites

- Python 3.x
- Git

### Installation

1.  Clone the repository (or download the files).
2.  Navigate into the project directory:
    ```bash
    cd markov-transition-fields-project
    ```
3.  Install the required Python libraries:
    ```bash
    pip install pandas numpy matplotlib scikit-learn scikit-image
    ```

### Data

The script requires the `ETTm1.csv` dataset. Due to its size, it is not included in this repository. Please download it from the official source and place it in the root of the project folder.

- **Download Link:** [ETTm1.csv](https://raw.githubusercontent.com/zhouhaoyi/Informer2020/main/data/ETT/ETTm1.csv)

## How to Run

Once the setup is complete and the data file is in place, run the script from your terminal:

```bash
python analyze_mtf.py