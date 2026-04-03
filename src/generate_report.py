import os
from fpdf import FPDF
from datetime import datetime

class PDFReport(FPDF):
    def header(self):
        # Arial bold 15
        self.set_font('Arial', 'B', 16)
        # Title
        self.cell(0, 10, 'Financial Fraud Detection System', 0, 1, 'C')
        self.set_font('Arial', '', 12)
        self.cell(0, 10, 'Comprehensive Technical and Functional Overview', 0, 1, 'C')
        self.line(10, 30, 200, 30)
        self.ln(10)

    def footer(self):
        # Position at 1.5 cm from bottom
        self.set_y(-15)
        # Arial italic 8
        self.set_font('Arial', 'I', 8)
        # Page number
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', 0, 0, 'C')
        
    def add_section_title(self, title):
        self.set_font('Arial', 'B', 14)
        self.set_text_color(10, 50, 100)
        self.cell(0, 10, title, 0, 1, 'L')
        self.set_text_color(0, 0, 0)
        self.ln(2)
        
    def add_subsection_title(self, title):
        self.set_font('Arial', 'B', 12)
        self.set_text_color(30, 80, 130)
        self.cell(0, 8, title, 0, 1, 'L')
        self.set_text_color(0, 0, 0)
        self.ln(1)
        
    def add_paragraph(self, text):
        self.set_font('Arial', '', 11)
        # MultiCell handles wrapping naturally
        self.multi_cell(0, 6, text)
        self.ln(4)
        
    def add_bullet(self, title, text):
        self.set_font('Arial', 'B', 11)
        self.cell(10, 6, chr(149), 0, 0, 'R')
        self.cell(50, 6, title + ':', 0, 0)
        self.set_font('Arial', '', 11)
        # we calculate how much width is left for text
        self.multi_cell(0, 6, text)
        self.ln(2)

def generate_report():
    pdf = PDFReport()
    pdf.alias_nb_pages()
    pdf.add_page()
    
    # --- 1. Executive Summary ---
    pdf.add_section_title("1. Executive Summary")
    pdf.add_paragraph("This project is a complete, end-to-end Machine Learning solution designed to act as a highly intelligent digital security guard. Its primary purpose is to automatically detect fraudulent credit card transactions among legitimate ones, ensuring financial safety for customers and institutions.")
    pdf.add_paragraph("In simple terms, whenever a credit card transaction occurs, the system analyzes it in real-time, instantly evaluating mathematical patterns to flag suspicious behavior. A web-based dashboard provides transparency, allowing human operators to monitor predictions, understand how decisions are made, and manually simulate transactions to verify the AI's behavior.")

    # --- 2. What is the Dataset About? ---
    pdf.add_section_title("2. Understanding the Dataset")
    pdf.add_paragraph("The foundation of this AI project is the 'Credit Card Fraud Detection' dataset. This dataset is famous in the Machine Learning community and contains real bank transactions made by credit cards in September 2013 by European cardholders.")
    
    pdf.add_subsection_title("What does the dataset contain?")
    pdf.add_paragraph("The dataset consists of 284,807 total transactions that happened over two days. To protect the private financial information of the users, the original data fields (like names, card numbers, locations) were mathematically transformed into numbers (Principal Component Analysis or PCA).")
    
    pdf.add_bullet("Time", "The seconds elapsed between this transaction and the very first transaction in the dataset.")
    pdf.add_bullet("V1 to V28", "28 numeric features representing the hidden patterns of the transaction.")
    pdf.add_bullet("Amount", "The total monetary value of the transaction (e.g., $10.50).")
    pdf.add_bullet("Class", "The answer key. '0' means Normal (Legitimate), and '1' means Fraudulent.")

    pdf.add_subsection_title("The Core Challenge: Extreme Imbalance")
    pdf.add_paragraph("If you look closely at the data, you will see a massive problem: Out of 284,807 transactions, only 492 are fraudulent. This means frauds account for a tiny 0.17% of all behavior. "
                      "If an AI simply guessed 'Every transaction is Normal!' it would be 99.83% strictly accurate, but entirely useless, missing every single criminal. "
                      "This extreme imbalance dictates our entire technical approach: predicting the rare needles in a massive haystack.")

    pdf.add_page()

    # --- 3. What is the Project About? ---
    pdf.add_section_title("3. How Does the Project Work? (The Technical Pipeline)")
    pdf.add_paragraph("To solve this problem, we built an advanced data science pipeline that trains three different models to collaborate and learn from the data.")
    
    pdf.add_subsection_title("Step 1: Data Preprocessing (Cleaning the Data)")
    pdf.add_paragraph("Raw numbers aren't always ready for an AI. We first process them:")
    pdf.add_bullet("Scaling", "The 'Amount' and 'Time' columns are on vastly different numerical scales from the V1-V28 columns. We use a 'StandardScaler' to squish them all into a universal, comparable format.")
    pdf.add_bullet("SMOTE Balancing", "Because of the extreme 0.17% imbalance, the models will struggle to learn what a crime looks like. We use SMOTE (Synthetic Minority Over-sampling Technique) to artificially synthesize fake, but mathematically realistic, fraudulent transactions during training. We balance the dataset 50/50, ensuring the AI strictly studies criminal patterns without being distracted by just how rare they are.")

    pdf.add_subsection_title("Step 2: Training the Brains")
    pdf.add_paragraph("We don't rely on just one program; we developed a multi-model ensemble:")
    pdf.add_bullet("1. Logistic Regression", "A solid, standard statistical model that establishes our baseline. It's fast and reliable.")
    pdf.add_bullet("2. Random Forest", "An advanced algorithm that creates hundreds of different 'Decision Trees'. Each tree votes independently on whether a transaction is fraudulent, and the majority wins. This is superb at catching complex patterns.")
    pdf.add_bullet("3. XGBoost", "Extreme Gradient Boosting. This is our state-of-the-art performer. It builds trees sequentially, with each new tree designed purely to correct the mistakes of the previous ones. It is brutally effective at this specific task.")

    pdf.add_subsection_title("Step 3: Evaluation (Measuring Success)")
    pdf.add_paragraph("Because of the imbalance (0.17%), we ignore standard 'Accuracy'. Instead, we evaluate our models using:")
    pdf.add_bullet("Recall", "The most important metric for banks. It measures: 'Out of all the actual criminals, how many did the system catch?' A high recall means almost no fraud slips through.")
    pdf.add_bullet("Precision", "It measures: 'When the system flags a transaction as fraud, how often is it actually fraud?' This helps reduce false alarms that annoy legitimate customers.")
    pdf.add_bullet("F1-Score", "The mathematical balance between Recall and Precision.")

    pdf.add_page()

    # --- 4. The Dashboard and Interface ---
    pdf.add_section_title("4. The Web Application Dashboard")
    pdf.add_paragraph("To make this complex AI accessible, we built a modern, premium web interface using Flask. "
                      "Instead of operators looking at command-line text, they have a Command Center.")
    
    pdf.add_bullet("Real-Time Simulator", "Users can literally 'Pick a transaction' (either normal or fraudulent) and press 'Analyze'. The system will instantly ping the XGBoost AI model locally and return a split-second verdict: Normal or Fraudulent, alongside a confidence percentage.")
    pdf.add_bullet("Visual Analytics", "The dashboard actively pulls generated graphs ('Confusion Matrices') showing exactly how many transactions were correctly flagged vs missed. ")
    pdf.add_bullet("Feature Importance", "The dashboard dynamically renders a graph showing WHICH features tipped off the AI the most. Often, fields like V14, V10, and V17 represent the strongest fingerprints of criminal behavior.")

    # --- 5. Conclusion ---
    pdf.add_section_title("5. Conclusion & The Value Provided")
    pdf.add_paragraph("This Financial Fraud Detection Project bridges the gap between raw, messy data and actionable, real-time security. "
                      "By utilizing advanced balancing techniques (SMOTE) and top-tier algorithms (XGBoost & Random Forest), the system protects against vast financial loss. "
                      "Simultaneously, the custom Flask dashboard provides full transparency and an easy-to-use simulator interface, proving that heavy mathematical AI concepts can be translated into powerful, simple, business-facing tools.")

    # Output the PDF
    pdf_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "Fraud_Detection_System_Report.pdf")
    pdf.output(pdf_path)
    print(f"Report securely generated at: {pdf_path}")

if __name__ == "__main__":
    generate_report()
