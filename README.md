# 基于机器学习的 GitHub Issue 自动分类系统

本项目是一个课程项目，仓库地址：

```text
https://github.com/wenweijin43-cloud/software-ai-pro
```

项目实现了一个 GitHub Issue 自动分类系统。用户输入 Issue 的 `title` 和 `body`，系统会预测该 Issue 的类别，例如：

- `bug`
- `enhancement`
- `question`

项目包含完整机器学习流程：数据读取、文本预处理、TF-IDF 特征提取、多模型训练对比、实验评估、最优模型保存、命令行预测和 Streamlit 网页界面。

## 1. 项目背景

在软件开发过程中，GitHub Issue 是开发者、用户和维护者提交 Bug、功能需求、使用问题和改进建议的重要渠道。随着开源项目规模不断增大，Issue 数量也会快速增长。如果完全依赖人工分类和标注，会消耗大量维护成本。

因此，本项目使用自然语言处理和机器学习方法，对 GitHub Issue 文本进行自动分类，从而辅助软件维护者进行 Issue 分流和项目管理。

## 2. 主要功能

- 支持读取 CSV 格式数据集。
- 数据字段包括 `title`、`body`、`label`。
- 自动合并 `title` 和 `body` 为完整文本。
- 自动处理缺失值。
- 自动划分训练集和测试集。
- 针对 GitHub Issue 文本进行清洗：
  - 转小写
  - 去除 URL
  - 去除 Markdown 标记
  - 去除代码块
  - 去除特殊符号
  - 去除多余空格
- 使用 TF-IDF 提取文本特征。
- 支持 unigram 和 bigram。
- 对比多种机器学习模型：
  - Multinomial Naive Bayes
  - Logistic Regression
  - Linear SVM
  - Random Forest
- 使用 Accuracy、Precision、Recall、F1-score、Macro-F1 进行评估。
- 自动生成结果 CSV 和图表。
- 自动保存 Macro-F1 最高的最优模型。
- 支持命令行预测。
- 支持 Streamlit 网页界面预测。

## 3. 项目结构

```text
github-issue-classifier/
│
├── data/
│   └── sample_issues.csv
│
├── models/
│   ├── best_model.joblib
│   ├── vectorizer.joblib
│   ├── label_encoder.joblib
│   └── metadata.json
│
├── results/
│   ├── results.csv
│   ├── accuracy_comparison.png
│   ├── macro_f1_comparison.png
│   ├── confusion_matrix.png
│   └── classification_reports.txt
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
│
├── app.py
├── predict.py
├── requirements.txt
├── README.md
└── readme1.md
```

## 4. 环境要求

建议使用：

- Python 3.9 或更高版本
- pip
- Windows、macOS 或 Linux 均可运行

主要依赖：

- pandas
- scikit-learn
- matplotlib
- joblib
- streamlit

## 5. 下载项目

如果你想在自己的电脑上运行本项目，可以先克隆仓库：

```bash
git clone https://github.com/wenweijin43-cloud/software-ai-pro.git
```

进入项目目录：

```bash
cd software-ai-pro
```

如果你是直接下载 ZIP 压缩包，也可以解压后进入项目根目录。

## 6. 安装依赖

在项目根目录执行：

```bash
pip install -r requirements.txt
```

如果电脑里同时安装了多个 Python 版本，也可以使用：

```bash
python -m pip install -r requirements.txt
```

## 7. 数据集说明

项目自带示例数据集：

```text
data/sample_issues.csv
```

该文件包含 60 条样例数据，字段如下：

| 字段 | 含义 |
|---|---|
| `title` | GitHub Issue 标题 |
| `body` | GitHub Issue 正文 |
| `label` | Issue 类别 |

示例：

```csv
title,body,label
"App crashes on startup","When I open the desktop app it immediately crashes.","bug"
"Add dark mode toggle","Please provide a theme switcher.","enhancement"
"How do I configure the dataset path?","Which argument should I use?","question"
```

如果要使用自己的数据集，只需要准备同样格式的 CSV 文件，并保证包含：

```text
title,body,label
```

这三列。

## 8. 训练模型

使用项目自带样例数据训练模型：

```bash
python src/train.py --data data/sample_issues.csv
```

训练完成后，程序会自动：

1. 读取数据集。
2. 清洗 Issue 文本。
3. 使用 TF-IDF 提取文本特征。
4. 训练四种分类模型。
5. 输出每个模型的评估指标。
6. 生成结果文件和图表。
7. 选择 Macro-F1 最高的模型作为最优模型。
8. 将最优模型保存到 `models/` 目录。

训练命令支持一些可选参数，例如：

```bash
python src/train.py --data data/sample_issues.csv --max-features 10000 --ngram-min 1 --ngram-max 2 --remove-stopwords
```

常用参数说明：

| 参数 | 作用 | 默认值 |
|---|---|---|
| `--data` | CSV 数据集路径 | `data/sample_issues.csv` |
| `--max-features` | TF-IDF 最大特征数量 | `5000` |
| `--ngram-min` | 最小 n-gram | `1` |
| `--ngram-max` | 最大 n-gram | `2` |
| `--test-size` | 测试集比例 | `0.2` |
| `--remove-stopwords` | 是否去除英文停用词 | 默认不启用 |

## 9. 查看训练结果

训练完成后，实验指标会保存到：

```text
results/results.csv
```

其中包括：

- Accuracy
- Precision
- Recall
- F1-score
- Macro-F1

详细分类报告保存到：

```text
results/classification_reports.txt
```

图表保存到：

```text
results/accuracy_comparison.png
results/macro_f1_comparison.png
results/confusion_matrix.png
```

其中：

- `accuracy_comparison.png`：各模型 Accuracy 对比图
- `macro_f1_comparison.png`：各模型 Macro-F1 对比图
- `confusion_matrix.png`：最优模型混淆矩阵图

## 10. 命令行预测

训练完成后，可以使用 `predict.py` 对新的 GitHub Issue 进行分类。

示例：

```bash
python predict.py --title "app crashes on startup" --body "When I open the app, it immediately crashes."
```

输出示例：

```text
Predicted label: bug
Class probabilities:
  bug: 0.5212
  question: 0.2517
  enhancement: 0.2271
```

再例如：

```bash
python predict.py --title "Add export button" --body "Please add a CSV export feature to the dashboard."
```

可能输出：

```text
Predicted label: enhancement
```

注意：如果最优模型不支持 `predict_proba`，程序只会输出预测类别，不会输出概率。

## 11. Streamlit 网页界面

本项目提供了一个简单的网页预测界面。

启动命令：

```bash
streamlit run app.py
```

如果 `streamlit` 命令无法识别，可以使用：

```bash
python -m streamlit run app.py
```

启动成功后，终端会显示类似地址：

```text
Local URL: http://localhost:8501
```

在浏览器打开：

```text
http://localhost:8501
```

网页使用步骤：

1. 在 `Issue Title` 输入框中填写 Issue 标题。
2. 在 `Issue Body` 文本框中填写 Issue 正文。
3. 点击 `Predict` 按钮。
4. 页面会显示预测类别。
5. 如果模型支持概率输出，页面会显示各类别概率图。

## 12. 使用自己的数据重新训练

假设你准备了一个新的数据集：

```text
data/my_issues.csv
```

文件格式如下：

```csv
title,body,label
"login returns 500","The login API returns server error.","bug"
"add pdf export","Please support PDF export.","enhancement"
"how to install","How do I install this project?","question"
```

重新训练：

```bash
python src/train.py --data data/my_issues.csv
```

训练完成后，`models/` 目录中的模型会自动更新。之后运行 `predict.py` 或 `streamlit run app.py` 时，会使用新的最优模型。

## 13. 推荐运行流程

第一次运行项目时，建议按下面顺序操作：

```bash
git clone https://github.com/wenweijin43-cloud/software-ai-pro.git
cd software-ai-pro
pip install -r requirements.txt
python src/train.py --data data/sample_issues.csv
python predict.py --title "training crashes when using GPU" --body "RuntimeError CUDA out of memory"
streamlit run app.py
```

## 14. 常见问题

### 14.1 运行预测时报错找不到模型文件

如果看到类似错误：

```text
Missing model artifacts
```

说明还没有训练模型，先运行：

```bash
python src/train.py --data data/sample_issues.csv
```

### 14.2 Streamlit 无法启动

先确认依赖已经安装：

```bash
pip install -r requirements.txt
```

如果仍然无法启动，可以尝试：

```bash
python -m streamlit run app.py
```

### 14.3 自己的数据集训练失败

请检查 CSV 文件是否包含以下三列：

```text
title,body,label
```

列名必须完全一致，`label` 不能为空。
