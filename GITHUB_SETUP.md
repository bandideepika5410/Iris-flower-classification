# 🚀 GitHub Repository Setup Guide

Follow these steps to publish your project to GitHub.

---

## Step 1 — Create a GitHub Repository

1. Go to [https://github.com](https://github.com) and sign in
2. Click the **"+"** icon → **"New repository"**
3. Fill in:
   - **Repository name:** `iris-flower-classification`
   - **Description:** `ML project to classify Iris flowers using Logistic Regression, KNN, Decision Tree & Random Forest`
   - **Visibility:** Public ✅ (recommended for internship portfolio)
   - **Do NOT** check "Initialize with README" (we already have one)
4. Click **"Create repository"**

---

## Step 2 — Set Up Git Locally

Open your terminal/command prompt inside the project folder:

```bash
# Navigate to the project folder
cd iris-flower-classification

# Initialize git
git init

# Set your identity (first time only)
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

---

## Step 3 — Connect & Push to GitHub

```bash
# Stage all files
git add .

# Create the first commit
git commit -m "feat: initial commit — Iris classification ML pipeline"

# Rename branch to main (modern standard)
git branch -M main

# Add your GitHub remote (replace <your-username> with your GitHub username)
git remote add origin https://github.com/<your-username>/iris-flower-classification.git

# Push to GitHub
git push -u origin main
```

---

## Step 4 — Verify on GitHub

Visit:
```
https://github.com/<your-username>/iris-flower-classification
```

You should see all your files, the README rendered beautifully, and the full project structure.

---

## Step 5 — Update the README

Edit `README.md` and update:
- `[Your Name]` → your actual name
- `your.email@example.com` → your email
- The LinkedIn profile link
- The badge links with your GitHub username

Then push the update:
```bash
git add README.md
git commit -m "docs: update author info in README"
git push
```

---

## Step 6 — Add Report Images to README (Optional)

To show the generated charts in your README, add this to the README.md after running `python main.py`:

```markdown
## 📈 Sample Visualizations

### Feature Distributions
![Feature Distributions](reports/feature_distributions.png)

### Confusion Matrix
![Confusion Matrix](reports/confusion_matrix.png)

### Model Comparison
![Model Comparison](reports/model_comparison.png)
```

Then:
```bash
git add reports/ README.md
git commit -m "docs: add generated report images"
git push
```

---

## ✅ You're Done!

Your project is now live on GitHub. Share the link with your internship supervisor as your portfolio project.

**Example final URL:**  
`https://github.com/your-username/iris-flower-classification`
