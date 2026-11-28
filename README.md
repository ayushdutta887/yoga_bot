# Yoga Bot: Deep Learning based Yoga Posture Detection

A final-year B.Tech project that detects a yoga asana from a camera or image, judges whether it is performed correctly, and gives joint-level feedback to help the user improve.

## How it works

```
Camera / image  ->  Pose estimation (MediaPipe)  ->  Angle & distance features
                ->  Asana classification  ->  Right/wrong assessment  ->  Corrective feedback
```

1. **Pose estimation:** MediaPipe extracts body landmarks from each image or video frame.
2. **Feature extraction:** joint angles and distances are computed from the landmarks.
3. **Classification:** a model identifies the asana and whether it is a right or wrong execution.
4. **Feedback:** incorrect joints are flagged, along with a posture score.

## Project structure

```
yoga_bot/
├── data/
│   └── raw/            # dataset images and videos (videos are NOT in the repo, see below)
├── outputs/            # extracted landmarks (e.g. landmarks_all.csv) and results
├── src/                # scripts (data inspection, landmark extraction, recovery of failed detections)
├── requirements.txt    # Python dependencies
└── README.md
```

## Getting started

### 1. Clone the repo
```bash
git clone https://github.com/ayushdutta887/yoga_bot.git
cd yoga_bot
```

### 2. Set up the environment
**Windows (PowerShell)**
```powershell
python -m venv yoga-env
yoga-env\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux**
```bash
python3 -m venv yoga-env
source yoga-env/bin/activate
pip install -r requirements.txt
```

### 3. Download the data
The raw videos are too large for GitHub, so they are shared separately.

- **Videos:** download from [Google Drive](PASTE_DRIVE_LINK_HERE), unzip, and place the folders inside `data/raw/Videos/`.
- **Images:** the image dataset comes from [Mendeley Data (jc4mmnvcdk)](https://data.mendeley.com/datasets/jc4mmnvcdk), with right and wrong executions for each asana.

After setup, the folder should look like:
```
data/raw/Videos/<Asana name>/<Asana name> Right Steps/...
data/raw/Videos/<Asana name>/<Asana name> Wrong Steps/...
```

### 4. Run the scripts
```bash
python src/inspect_data.py
```
Other scripts live in `src/`. Open a file to see what it does and which arguments it needs.

## Dataset

The dataset has right and wrong executions of each asana (11,344 images across 10 asanas). Our training shortlist is Tadasana, Marjariasana, Bhujangasana, Ardhakati Chakrasana and Parvatasana.

## Status

- [x] Dataset collected and inspected
- [x] MediaPipe landmark extraction run on the dataset
- [ ] Recovering images where no pose was detected
- [ ] Feature engineering (joint angles and distances)
- [ ] Asana classification and right/wrong assessment
- [ ] Corrective feedback and posture score
- [ ] Final demo

Planned evaluation: accuracy, precision, recall, F1-score and confusion matrix.

## Contributing

Contributions from teammates and friends are welcome.

1. **Fork** this repo (button at the top right of the GitHub page).
2. Clone your fork and create a branch:
   ```bash
   git clone https://github.com/<your-username>/yoga_bot.git
   git checkout -b my-feature
   ```
3. Make your changes and commit:
   ```bash
   git add .
   git commit -m "Describe your change"
   git push origin my-feature
   ```
4. Open a **Pull Request** against `main` on GitHub.

Please do not commit large files (videos, trained models, virtual environments). They are already listed in `.gitignore`.

## Team

- Ayush Dutta
- *(add teammates here)*

B.P. Poddar Institute of Management and Technology, Kolkata

## License

*(Add a license, e.g. MIT, or remove this section.)*
