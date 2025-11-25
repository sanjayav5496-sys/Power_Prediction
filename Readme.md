Machine Learning Based Power Prediction in VLSI Circuits
📘 Project Overview

Power estimation is one of the most critical steps in VLSI circuit design. Traditional gate-level or RTL-level power analysis using EDA tools is:

❌ Slow

❌ Computationally expensive

❌ Not suitable for early-stage architecture exploration

This project presents an ML-based power prediction model that predicts the dynamic power consumption of VLSI circuits directly from their structural description (.txt / Verilog-like modules).

The model uses feature extraction + machine learning regression techniques to estimate power with high accuracy.

🚀 Key Features

✔ Automatic feature extraction from circuit descriptions

✔ ML models trained on custom VLSI circuit datasets

✔ Supports AND, OR, NAND, NOR, MUX, Adders, Counters, Registers, Multipliers, etc.

✔ Trained model is saved as merged_model.pkl

✔ Easy-to-use prediction script (ML_model_user_input.py)

✔ Modular structure for scalability

✔ Ready for deployment or further research

🧠 Architecture / Workflow

Input: VLSI module text file

Feature Extraction (imp_ML.py)

gate count

operator usage

fan-in / fan-out

number of nets

switching indicators (if available)

Dataset Preparation

Model Training (ML_model.py)

Random Forest Regressor

Multi-Output Regressor

Model Saving

Prediction (ML_model_user_input.py)

User provides circuit file

Model predicts dynamic power

📊 Machine Learning Models Used

Random Forest Regressor

Gradient Boosting (optional)

MultiOutputRegressor

CountVectorizer / Custom NLP Features

The model was selected based on performance, training stability, and ability to generalize across different circuits.

📈 Results

The trained model achieved:

High R² score

Low Mean Absolute Error (MAE)

Predictions stable across various gate-level circuits

See:
✔ merged_summary.txt for metrics
✔ results/sample_output.csv for sample predictions

🧪 How to Run the Project
1️⃣ Install Requirements
pip install -r requirements.txt

2️⃣ Train the Model (optional)

If you want to retrain:

python src/ML_model.py


This will:

Read dataset

Extract features

Train ML model

Save model as merged_model.pkl

3️⃣ Predict Power for a Circuit File

Place your circuit file inside:

data/circuits/


Then run:

python src/ML_model_user_input.py


Example output:

Predicted Dynamic Power: 0.482 mW

🧮 Input Format Example

Example: module_and_gate.txt

module and_gate(A, B, Y);
   input A, B;
   output Y;
   assign Y = A & B;
endmodule

📌 Applications

Early-stage VLSI architecture exploration

Rapid power estimation without EDA tools

Optimization of RTL design

Teaching / research in VLSI & ML

ML-based CAD tools


© License

This project uses the MIT License (free for research and development).


💬 Author

Sanjay A V
Machine Learning & VLSI Enthusiast
AI/ML + Hardware Research

