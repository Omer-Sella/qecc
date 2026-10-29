import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import seaborn as sns
from dataclasses import dataclass #, field
import fnmatch
import json
from qecc.polynomialCodes import generateBicycleCode
from qecc.codeUtilities import sameCode
#import copy 
import bisect
from openpyxl import load_workbook
from operator import attrgetter
from qecc.polynomialCodes import generateABmatrices, bicycleCodeFromAB
from qecc.logicals import calculateCodeDimension
import shutil
#from qecc.utils import NAMED_ERROR_RANGES
from matplotlib.transforms import Bbox  
import textwrap
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
from pathlib import Path
from openpyxl import load_workbook
import glob
from matplotlib import font_manager

FONT_AWESOME = font_manager.FontProperties(fname=(
    r"C:\Users\Omer\AppData\Local\Programs\MiKTeX\fonts\opentype"
    r"\public\fontawesome5\FontAwesome5Free-Solid-900.otf"))
SNOWFLAKE, FIRE = "\uf2dc", "\uf06d" # Instead of \u2744, U0001F525

FONT_SIZE = 12
TICKS_FONT_SIZE = 10
SUMMARY_FONT_SIZE = 10
FIGURE_TITLE_FONT_SIZE = 14
TEST_ERROR_RANGE = np.linspace(10**-4, 10**-1, 5)

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN  = "#009E73"   

ENCODER_COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
SEED_MARKERS = ["o", "s", "^", "D", "v", "P"]


from qecc.utils import baselines
#allSizes = ((6,6), (9,6),(12,6),(15,3),
#            (21,18), (3,27),(5,15))

"""
Geometric5 reward with error range normalization:
Reward for code 108_8_10 was calculated as 0.5455695787963828 
Reward for code 144_12_12 was calculated as 0.5546604878872918 
Reward for code 288_12_18 was calculated as 0.6001150333418372 
Reward for code 360_12_24 was calculated as 0.6092059424327464 
Reward for code 72_12_6 was calculated as 0.3460360942686508 
Reward for code 756_16_34 was calculated as 0.6546604878872919 
Reward for code 90_8_10 was calculated as 0.506331144559866 


linear5 reward with and without normalization
Reward for code 108_8_10 is 0.0374625 engineered reward is: 0.375
Reward for code 144_12_12 is 0.037462499999999996 engineered reward is: 0.37499999999999994
Reward for code 288_12_18 is 0.041958 engineered reward is: 0.42
Reward for code 360_12_24 is 0.03996 engineered reward is: 0.4
Reward for code 72_12_6 is 0.035964 engineered reward is: 0.36000000000000004
Reward for code 756_16_34 is 0.0384615 engineered reward is: 0.385
Reward for code 90_8_10 is 0.035964 engineered reward is: 0.36000000000000004

[[n,k,d]] NetEncoding
Rater ℓ,m A B
[[72,12,6]] 1/12 6,6 x3+y+y2 y3+x+x2 Reward for code 72_12_6 is 0.035964 engineered reward is: 0.36000000000000004
[[90,8,10]] 1/23 15,3 x9+y+y2 1+x2+x7 Reward for code 90_8_10 is 0.035964 engineered reward is: 0.36000000000000004
[[108,8,10]] 1/27 9,6 x3+y+y2 y3+x+x2 Reward for code 108_8_10 is 0.0374625 engineered reward is: 0.375
[[144,12,12]] 1/24 12,6 x3+y+y2 y3+x+x2 Reward for code 144_12_12 is 0.037462499999999996 engineered reward is: 0.37499999999999994
[[288,12,18]] 1/48 12,12 x3+y2+y7 y3+x+x2 Reward for code 288_12_18 is 0.041958 engineered reward is: 0.42
[[360,12,≤24]] 1/60 30,6 x9+y+y2 y3+x25+x26 Reward for code 360_12_24 is 0.03996 engineered reward is: 0.4
[[756,16,≤34]] 1/95 21,18 x3+y10+y17 y5+x3+x1 Reward for code 756_16_34 is 0.0384615 engineered reward is: 0.385

  ┌────────────────┬───────────┬─────────┬────────┬───────────┬────────────┐
  │  [[n, k, d]]  │  Rate r   │ d_circ  │  p_0   │  p_L(p1)  │  p_L(p2)  │
  ├────────────────┼───────────┼─────────┼────────┼───────────┼────────────┤
  │ [[72,  12,  6]]│   1/12    │   ≤6    │ 0.0048 │  7×10⁻⁵  │  7×10⁻⁸  │
  │ [[90,   8, 10]]│   1/23    │   ≤8    │ 0.0053 │  5×10⁻⁶  │  4×10⁻¹⁰ │
  │ [[108,  8, 10]]│   1/27    │   ≤8    │ 0.0058 │  3×10⁻⁶  │  1×10⁻¹⁰ │
  │ [[144, 12, 12]]│   1/24    │   ≤10   │ 0.0065 │  2×10⁻⁷  │  8×10⁻¹³ │
  │ [[288, 12, 18]]│   1/48    │   ≤18   │ 0.0069 │  2×10⁻¹² │  1×10⁻²² │
  └────────────────┴───────────┴─────────┴────────┴───────────┴────────────┘
"""



@dataclass
class VisitedCode:
    l: int
    m: int
    aX: np.ndarray
    bX: np.ndarray
    aY: np.ndarray
    bY: np.ndarray
    #weightsX: np.ndarray
    #weightsZ: np.ndarray
    Hx: np.ndarray 
    Hz: np.ndarray 
    reward: float
    

def findWorstCodes(pathToCodeLogs, numberOfWorstCodesToGet = 100):
    aggregatedCodes = []  # bits tuple -> [counts (5,), samples, k]
    worstRewards = []
    for dirpath, _dirnames, filenames in os.walk(pathToCodeLogs):
        for name in fnmatch.filter(filenames, "codeEvaluations_*.jsonl"):
            with open(os.path.join(dirpath, name)) as fid:
                for line in fid:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        aX = record["aX"]
                        bX = record["bX"]
                        aY = record["aY"]
                        bY = record["bY"]
                        l = int(record["env_l"])
                        m = int(record["env_m"])
                        reward = float(record["reward"])
                        combinedErrorRate = np.asarray(record["logicalErrorCounts"], dtype=np.int64) + \
                                    np.asarray(record["decoderFailureCounts"], dtype=np.int64)
                        logicalQubits = int(record["numberOfLogicalQubits"])
                        Hx,Hz = generateBicycleCode(l,m, aX, aY, bX, bY)
                        #wX = codeWeights(Hx)
                        #wZ = codeWeights(Hz)
                        #code = VisitedCode(l,m,aX,bX,aY,bY,wX, wZ, Hx, Hz, reward)
                        code = VisitedCode(l,m,aX,bX,aY,bY, Hx, Hz, reward)
                        # Check if the new code is the same as a previously logged code:
                        if len(aggregatedCodes) < numberOfWorstCodesToGet: # Populate the list
                            bisect.insort(aggregatedCodes, code, key=attrgetter("reward"))
                            
                            
                        else: # The list is full of codes, check if this code is different
                            if not np.any([sameCode([code.Hx,code.Hz],[c.Hx,c.Hz]) for c in aggregatedCodes]): # The code is different than all codes in the list, check if its a worse performing code
                                if code.reward < aggregatedCodes[-1].reward:
                                    bisect.insort(aggregatedCodes, code, key=attrgetter("reward"))
                        if len(aggregatedCodes) > numberOfWorstCodesToGet:
                            aggregatedCodes = aggregatedCodes[0:numberOfWorstCodesToGet]
                    except json.JSONDecodeError:
                        continue  # tolerate a truncated last line from a killed run
    return aggregatedCodes
                    
                                

def clipLine(s, maxLen=42):
    # if len(s) <= maxLen:
    #     returnedList = [s]
    # else:
    #     returnedList = [s[:maxLen], s[maxLen:]] # Ad-hoc solution, but realistically that's all I need
    return textwrap.wrap(s, maxLen) or [""]

def readComments(filePath):
    """Parse the '# key = value' comment header of an experiment.txt into a dict of strings.
    Returns {} if the file has no comment header (older runs have none)."""
    comments = {}
    with open(filePath) as fh:
        for line in fh:
            if not line.startswith("#"):
                continue                        # data rows have no leading '#'
            body = line.lstrip("#").strip()     # "# env_l = 9" -> "env_l = 9"
            if "=" in body:
                key, _, value = body.partition("=")
                comments[key.strip()] = value.strip()   # {"env_l": "9", ...}
    return comments

def markUnfreeze(a, xData, yData, label="encoder unfrozen", boxAt=(0.5, 0.88)):
    a.annotate(
        label,
        xy=(xData, yData), xycoords="data",              # tip: the real data point at the unfreeze eval
        xytext=boxAt,      textcoords="axes fraction",   # box: a fixed clear spot (tweak per panel)
        ha="center", va="center", fontsize=FONT_SIZE, color="#7a3200",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fff3e0", ec="#e08a3c", lw=1.2),
        arrowprops=dict(arrowstyle="-|>", color="#e08a3c", lw=1.3, shrinkB=6),
    )
def buildExcelRowFromComments(comments, folderPath):
    """Map a run's comments + folder path to {columnLetter: value}, matching the hand-built
    parameterSweep.xlsx table (data area columns H..W)."""
    def g(key):
        v = comments.get(key)
        return "" if v in (None, "None") else v

    surrogate = comments.get("model_surrogate_model_path")
    hasSurrogate = surrogate not in (None, "None", "")
    encoderShort = ""
    if hasSurrogate:
        parts = surrogate.replace("\\", "/").rstrip("/").split("/")
        encoderShort = "/".join(p for p in parts[-2:] if p)

    code = f"{comments['env_l']},{comments['env_m']}" if "env_l" in comments and "env_m" in comments else ""
    qeccDataPath = os.path.normcase(os.path.normpath(os.environ["QECC_DATA"]))
    path = os.path.normcase(os.path.normpath(folderPath))
    relativePath = os.path.relpath(path, qeccDataPath)
    dictForRow = {
        "G": relativePath,
        "H": folderPath,                              # Job name / folder name
        "I": int(comments.get("seed_for_environment")) if comments.get("seed_for_environment") else None,               # Seed
        "J": code,                                    # Code
        "K": int(comments.get("env_minimum_number_of_qubits")) if comments.get("env_minimum_number_of_qubits") else None,       # Minimum number of qubits
        "M": comments.get("model_architecture"),                 # Network architecture
        "N": "Yes" if hasSurrogate else "No",         # Use pretrained encoder
        "O": float(comments.get("encoder_lr_factor")) if comments.get("encoder_lr_factor") else None,                  # Encoder lr factor
        "P": float(comments.get("index_to_unfreeze_encoder_updates")) if comments.get("index_to_unfreeze_encoder_updates") else None,  # Freeze until ?
        "Q": encoderShort,                            # Encoder
        "R": float(comments.get("entropy_eps")) if comments.get("entropy_eps") else None,                        # Entropy eps
        "S": "Done",                                  # Running / processed
        "T": int(comments.get("eval_rollout_length")) if comments.get("eval_rollout_length") else None #eval_rollout_lenth
    }
    return dictForRow


def appendToParameterSweep(xlsxPath, comments, folderPath, pngPath, experimentPath, sheetName="allData"):
    """Append one run as a new row to the parameter-sweep workbook. Dedupes by folder path
    (column H); adds the V/W hyperlink columns if missing. Returns True if a row was written."""
    if not xlsxPath or not os.path.exists(xlsxPath):
        print(f"[sweep] workbook not found, skipping: {xlsxPath}")
        raise ValueError("Workbook not found")
    XL_FOLDER_COLUMN = 8
    XL_COMMENTS_COLUMN = 23
    workBook = load_workbook(xlsxPath)    
    workSheet = workBook[sheetName] #if sheetName else workBook.active

    if workSheet["V1"].value in (None, ""):
        workSheet["V1"] = "Plot"
    if workSheet["W1"].value in (None, ""):
        workSheet["W1"] = "Data"

    # Check if the folder already appears in the excel
    normFolder = os.path.normcase(os.path.abspath(folderPath))
    for r in range(2, workSheet.max_row + 1):
        h = workSheet.cell(row=r, column=XL_FOLDER_COLUMN).value
        if h and os.path.normcase(os.path.abspath(str(h))) == normFolder:
            print(f"[sweep] already logged (row {r}), skipping: {folderPath}")
            return False

    # Get number of last row
    last = 1
    for r in range(2, workSheet.max_row + 1):
        for col in range(XL_FOLDER_COLUMN, XL_COMMENTS_COLUMN + 1):
            if workSheet.cell(row=r, column=col).value not in (None, ""):
                last = r
                break

    target = last + 1
    for colLetter, value in buildExcelRowFromComments(comments, folderPath).items():
        workSheet[f"{colLetter}{target}"] = value

    if pngPath and os.path.exists(pngPath):
        workSheet[f"V{target}"] = f'=HYPERLINK("{os.path.abspath(pngPath)}","plot")'
    if experimentPath and os.path.exists(experimentPath):
        workSheet[f"W{target}"] = f'=HYPERLINK("{os.path.abspath(experimentPath)}","experiment.txt")'
    try:
        workBook.save(xlsxPath)
    except PermissionError:
        alt = xlsxPath.replace(".xlsx", "_autofill.xlsx")
        workBook.save(alt)
        print(f"[sweep] '{os.path.basename(xlsxPath)}' is open in Excel; wrote to "
              f"'{os.path.basename(alt)}' instead. Close Excel to append directly.")
        return True
    print(f"[sweep] appended row {target}: {folderPath}")
    return True

def parsePolynomial(cell):
    """'[1 0 0 0 0 0]' -> np.array([1, 0, 0, 0, 0, 0]) of ints."""
    return np.fromstring(str(cell).strip().strip("[]"), sep=" ", dtype=int)

def analyseEvaluation(filePath, baseline = None):
    
    comments = readComments(filePath)
    env_l = int(comments["env_l"]) if "env_l" in comments else None
    env_m = int(comments["env_m"]) if "env_m" in comments else None
    
    codeParameters = f" for code parameters (l={comments['env_l']}, m={comments['env_m']})" if "env_l" in comments else ""
    sns.set_theme(style = "whitegrid")
    df = pd.read_csv(filePath, sep='\t', comment = "#")
    dfEvalNumber = df.groupby("evaluation number")
    
    height = 2
    width = 3
    rewardAxIndex = 0
    entropyAxIndex = 1
    stepsToBestAxIndex = 2
    #boxPlotAxIndex = 2
    numberOfLogicalQubitsAxIndex = 3
    

    fig, allAx = plt.subplots(height, width, figsize=(24, 10), sharex=True,
                                            gridspec_kw={"width_ratios": [4] + [6]*(width -1)})
    paperFig, paperAx =plt.subplots(figsize=(6, 3.2)) 
    allAx = allAx.flatten()
    newAx = []
    gs = allAx[0].get_gridspec()
    for i,a in enumerate(allAx):
        if i % width == 0:
            a.remove()
        else:
            newAx.append(a)
    axText = fig.add_subplot(gs[:,0])
    axText.set_axis_off()
    ax = np.array(newAx)
    polynomials = [p for p in ("postAction_aX","postAction_bX","postAction_aY","postAction_bY") if p in df.columns]
    xmin = 0
    xmax = len(dfEvalNumber.groups)
    baselineNumberOfQubits = 0
    if baseline is None and (env_l,env_m) in baselines.keys(): # Baseline was not given by the user, so # check if there is already a baseline in the dictionary at the top of this module                    
        if "env_reward_engineering" in comments:
            if comments["env_reward_engineering"].lower() == "true": # Remember that the comments are strings !
                baseline = baselines[(env_l,env_m)][f"reward_{comments.get('env_error_range')}"] # ERROR !!! I need to make sure I get the correct errorRange !!!
                baselineNumberOfQubits = baselines[(env_l,env_m)]["number of logical qubits"]
            else:
                baseline = baselines[(env_l,env_m)]["reward"]
                baselineNumberOfQubits = baselines[(env_l,env_m)]["number of logical qubits"]
                

    ###################### Plot everything reward related: #############################
    q10 = dfEvalNumber["reward"].quantile(0.10)
    q90 = dfEvalNumber["reward"].quantile(0.90)
    maxReward = dfEvalNumber["reward"].max()
    meanPerEval = dfEvalNumber["reward"].mean()
    trend = meanPerEval.rolling(window=30, center=True, min_periods=3).mean()
    coeffs = np.polyfit(meanPerEval.index, meanPerEval.values, 1)
    regression = pd.Series(np.polyval(coeffs, meanPerEval.index), index=meanPerEval.index)
    #gain = dfEvalNumber["reward"].last() - dfEvalNumber["reward"].first()
    #bestSoFar = dfEvalNumber["reward"].max().cummax()
    if baseline is not None: # Wow this is bad coding ! - basically, if either the user gave baseline or the baseline was found in the dict at the top of the file ...
        for a in [ax[rewardAxIndex], paperAx]:
            a.hlines(baseline, xmin, xmax, colors="0.5", linestyles=(0, (4, 3)), linewidth=1.2)
            a.axhspan(-1.05, 0, color="0.5", alpha=0.12, zorder=0)
    for a in [ax[rewardAxIndex], paperAx]: 
        #a.plot(bestSoFar.index, bestSoFar.values, color=GREEN, linewidth=1.6,
        #               linestyle="--", label="best so far")
        
        #a.plot(gain.index, gain.values, color=BLUE, linewidth=1.4, label="within-episode gain")
        a.axhline(0, color="0.5", linewidth=0.8)
        a.fill_between(q10.index, q10.values, q90.values,
                            alpha=0.15, color="#E69F00",
                            label="80% of evaluation")
        a.plot(maxReward.index, maxReward.values, color=BLUE, linewidth=1.6, label="Best")

        a.plot(meanPerEval.index, meanPerEval.values, color=ORANGE, linewidth=1.0, label="Average")

        #a.plot(trend.index, trend.values, color="black", linewidth=1.2,
        #           label="_trend (rolling mean over 50 evals)")
    #       
        a.plot(regression.index, regression.values,
                        linestyle="--", color="black", linewidth=1.2, label="_regression")
        # a.plot(meanPerEval.index, np.polyval(coeffs, meanPerEval.index),
        #             linestyle="--", color="black", label=f"slope {coeffs[0]:+.4f}/eval")


        annotationList = [(regression, f"slope {coeffs[0]:+.4f}/eval", "black", "bottom", 4),]
                            #(meanPerEval, "Mean", ORANGE, "top", -4),
                            #(trend, "Rolling averageTren", "black", "bottom", 4),]:
                            # (maxReward, "Best in eval", BLUE, "bottom", 4),]

        for series, label, color, va, dy in annotationList:
            a.annotate(label, (series.index[-1], series.values[-1]),
                                xytext=(-6, dy), textcoords="offset points",
                                ha="right", va=va, fontsize=TICKS_FONT_SIZE, color=color)

            a.text(0.005, baseline, f"Reference {baseline:.3f}",
                            transform=ax[rewardAxIndex].get_yaxis_transform(),
                            ha="left", va="bottom", fontsize=TICKS_FONT_SIZE, color="0.35")

            a.text(0.005, -0.03, "k < k$_{min}$",
                        transform=ax[rewardAxIndex].get_yaxis_transform(),
                        ha="left", va="top", fontsize=TICKS_FONT_SIZE, color="0.4")

            # Make sure the y axis doesn't go below -1
            a.set_ylim(bottom=-1.05)

            # Annotate where negative reward maps back to number of logical qubits
            kMin = int(comments["env_minimum_number_of_qubits"])
            kTicks = np.arange(0, kMin, 2)
            rTicks = (kTicks - kMin) / kMin
            for k, r in zip(kTicks, rTicks):
                a.text(0.005, r, f"k={k}",
                        transform=a.get_yaxis_transform(),
                        ha="left", va="center", fontsize=TICKS_FONT_SIZE, color="0.45")        

    # Set the figure property for the plots of the undiscounted reward.  Remember that entropy gets its own treatment.
    for i in [rewardAxIndex,]:
        ax[i].set_title('Undiscounted reward as a function of evaluation number' + codeParameters, fontsize = FONT_SIZE)
        ax[i].set_ylabel('Reward', fontsize = FONT_SIZE)
        ax[i].set_xlabel('Evaluation number', fontsize = FONT_SIZE)
        ax[i].legend(fontsize=FONT_SIZE)
    paperAx.legend(fontsize = FONT_SIZE)


############## plot information about the number of logical qubits ################
    if polynomials:
        for col in ["postAction_aX", "postAction_bX", "postAction_aY", "postAction_bY"]:
            df[col.replace("postAction_", "")] = df[col].apply(parsePolynomial)
        logicalQubits = []
        for _, row in df.iterrows():
            A, B = generateABmatrices(env_l, env_m, # 
                                        np.where(row["aX"] !=0)[0], 
                                        np.where(row["aY"] !=0)[0], 
                                        np.where(row["bX"] !=0)[0], 
                                        np.where(row["bY"] !=0)[0])
                    
            Hx, Hz = bicycleCodeFromAB(A, B)
            logicalQubits.append( calculateCodeDimension(Hx,Hz))
        df["Number of logical qubits"] = logicalQubits

    if "Number of logical qubits" in df.columns or polynomials:
        sns.lineplot(data = df, x="evaluation number", y = "Number of logical qubits", ax = ax[numberOfLogicalQubitsAxIndex], estimator="median", label = "Logical qubits median")
    
        bestIndex = df.groupby("evaluation number")["reward"].idxmax()   # first max on ties
        kOfBest = df.loc[bestIndex].set_index("evaluation number")["Number of logical qubits"]
        ax[numberOfLogicalQubitsAxIndex].plot(kOfBest.index, kOfBest.values,
                                              color="crimson", linewidth=1.6,
                                              label="Number of logical qubits for best performing code")
        ax[numberOfLogicalQubitsAxIndex].hlines(baselineNumberOfQubits, xmin, xmax, colors = "gray", linestyles = "dotted", label = f"Number of logical qubits for baseline code ({env_l},{env_m})")
        ax[numberOfLogicalQubitsAxIndex].legend(fontsize=FONT_SIZE)
    
    
    

    stepsToBest = (df.groupby("evaluation number")["reward"]
                 .apply(lambda s: int(np.argmax(s.to_numpy()))))   # argmax -> first max on ties
    ax[stepsToBestAxIndex].plot(stepsToBest.index, stepsToBest.values, marker="o", color = "crimson", label = "Minimum steps to best performing code")
    ax[stepsToBestAxIndex].set_title("Steps to best performing code per evaluation", fontsize=FONT_SIZE)
    ax[stepsToBestAxIndex].set_xlabel("Evaluation number", fontsize=FONT_SIZE)
    ax[stepsToBestAxIndex].set_ylabel("Step index of best (first max-reward) code", fontsize=FONT_SIZE)
    
    
    #####  ENTROPY plots ###########

    
    entropyColumns = [c for c in ("policy entropy",
                                "policy entropy aX", "policy entropy bX",
                                "policy entropy aY", "policy entropy bY")
                    if c in df.columns]

    if entropyColumns:
        meanByEval = dfEvalNumber[entropyColumns].mean()          # DataFrame: index=eval number, one col each
        for col in entropyColumns:
            isTotal = (col == "policy entropy")
            meanByEval[col].plot(
                ax=ax[entropyAxIndex],
                label="total" if isTotal else col.replace("policy entropy ", ""),
                color="black" if isTotal else None,               # components use the colour cycle
                linewidth=2.4 if isTotal else 1.4,
                linestyle="-"  if isTotal else "--",
                zorder=3       if isTotal else 2,
            )
        # If there is information about the entropy epsilon in the comments, include it in the title of the entropy plot.
        entropyInformationString = f" Ent. eps. = {comments['entropy_eps']}" if "entropy_eps" in comments else ""
        titleString = f"Policy entropy (total and per polynomial block)." + entropyInformationString
        ax[entropyAxIndex].set_title(titleString, fontsize = FONT_SIZE)
        ax[entropyAxIndex].set_xlabel("Evaluation number", fontsize = FONT_SIZE)
        ax[entropyAxIndex].set_ylabel("Entropy", fontsize = FONT_SIZE)
        ax[entropyAxIndex].legend(fontsize=FONT_SIZE)

    




    ############# Annotate encoder unfreeze if available ###############

    if "Encoder freeze" in df.columns:
        frozen = df["Encoder freeze"].astype(str).str.lower() == "true"   # normalise either dtype
        unfrozenRows = df.loc[~frozen, "evaluation number"]
        unfreezeEval = unfrozenRows.min() if len(unfrozenRows) else None    # None if never unfrozen in this run
        
        
        # If there is information about the encoder weights freeze / unfreeze include it as annotation in the plot.
        if unfreezeEval is not None:
            for a in [ax[entropyAxIndex], ax[rewardAxIndex], paperAx]:
                a.axvline(unfreezeEval, color="0.3", linestyle="--", linewidth=1)
            
                yTop = a.get_ylim()[1]
                # a.text(unfreezeEval - 1, yTop, SNOWFLAKE, ha="right", va="top", #snowflake
                #             fontsize=12, color="#5b8fd6", fontname="Segoe UI Emoji")
                # a.text(unfreezeEval, yTop, "$\\rightarrow$", ha="center", va="top", #rightarrow
                #             fontsize=11, color="0.3")
                # a.text(unfreezeEval + 1, yTop, FIRE, ha="left", va="top", #Flame  \U0001F525
                #             fontsize=12, fontname="Segoe UI Emoji", color="#d0641b")
                a.text(unfreezeEval - 1, yTop, SNOWFLAKE, ha="right", va="top",
                                    fontproperties=FONT_AWESOME, fontsize=FONT_SIZE, color="#5b8fd6")
                a.text(unfreezeEval, yTop, r"$\rightarrow$", ha="center", va="top",
                                    fontsize=11, color="0.3")
                a.text(unfreezeEval + 1, yTop, FIRE, ha="left", va="top",
                                    fontproperties=FONT_AWESOME, fontsize=FONT_SIZE, color="#d0641b")


            atUnfreeze = df["evaluation number"] == unfreezeEval
            rewardY  = df.loc[atUnfreeze, "reward"].mean()          # mean reward at that eval
            entropyY = df.loc[atUnfreeze, "policy entropy"].mean()  # mean total entropy at that eval
            evalOrder = sorted(df["evaluation number"].unique())
            pos = evalOrder.index(unfreezeEval)
            #markUnfreeze(ax[boxPLotAxIndex], pos,          rewardY)    # boxplot:  category-index x, reward y
            #markUnfreeze(ax[rewardAxIndex], unfreezeEval, rewardY)    # lineplot: value x,          reward y
            markUnfreeze(ax[entropyAxIndex], unfreezeEval, entropyY) 


    evalOrder = sorted(df["evaluation number"].unique())
    step = max(1, round(len(evalOrder) / 10))          # aim for ~10 labels
    tickPos = list(range(0, len(evalOrder), step))     # 0, 5, 10, ...


    for a in [*ax, paperAx]:
        a.set_xticks(tickPos)
        a.tick_params(labelbottom=True)
        a.set_xticklabels([evalOrder[i] for i in tickPos], fontsize = TICKS_FONT_SIZE)

    
    pathBreakdown = os.path.split(filePath)
    fig.suptitle(f"Evaluation summary {os.path.basename(pathBreakdown[0])}\n" , fontsize = FIGURE_TITLE_FONT_SIZE)

    
    text = [f"{k} = {v}" for k, v in sorted(comments.items(), key=lambda kv: not kv[0].startswith("env_"))] # put env_ variables first
    text.append(f"{os.path.basename(pathBreakdown[0])}")
    wrappedText = []
    for t in text:
        temp = clipLine(t)
        for tt in temp:
            wrappedText.append(tt)

    figureExplanatoryText = "\n".join(wrappedText)
    axText.text(0.0, 1.0, figureExplanatoryText, transform=axText.transAxes,
                va="top", ha="left", fontsize=SUMMARY_FONT_SIZE, family="monospace", clip_on=False)
    

    folderName = os.path.basename(pathBreakdown[0])
    plt.tight_layout()
    
    # Save output as a png image in the same folder
    imageName = os.path.join(pathBreakdown[0], f"postProcessing.png")    
    fig.savefig(fname = imageName, dpi = 100)
    paperImageName = os.path.join(pathBreakdown[0], f"paper_{folderName}.pdf")
    paperFig.savefig(fname = paperImageName, dpi = 200)

    # Save a copy with no commentary text
    axText.set_visible(False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    plotsBbox = Bbox.union([a.get_tightbbox(renderer) for a in ax]).transformed(fig.dpi_scale_trans.inverted())
    noCommentsImageName = os.path.join(pathBreakdown[0], f"no_comments_{folderName}.png")
    fig.savefig(noCommentsImageName, bbox_inches=plotsBbox, dpi = 100)
    axText.set_visible(True)
    plt.show()
    # Try appending the processed experiment to the list of experiments in the excel sheet
    try:
        
        appendToParameterSweep(
            os.path.join(os.environ.get("QECC_DATA"), "parameterSweep.xlsx"), #noqa
            comments,
            folderPath=pathBreakdown[0],
            pngPath=imageName,
            experimentPath=filePath,
        )
    except Exception as exc:
        print(f"[sweep] could not update spreadsheet: {exc}")
    
    return df


def crawl(dataFolder, baseline=None, skipProcessed = True):
    # Non-interactive backend, set BEFORE importing anything that pulls in pyplot,
    # so analyseEvaluation's plt.show() becomes a no-op and the crawl runs unattended.
    import matplotlib
    matplotlib.use("Agg")
    processed = 0
    skipped = 0
    failed = 0

    for dirpath, dirnames, filenames in os.walk(dataFolder):
        experiments = fnmatch.filter(filenames, "*experiment*")
        if not experiments:
            continue

        if any(Path(dirpath).glob("*.png")) and skipProcessed:
            print(f"Skipped {dirpath} since it has a png in it, looks processed.")
            skipped += 1
            continue

        for experiment in experiments:
            experimentPath = os.path.join(dirpath, experiment)    
            try:
                print(f"PROCESS: {experimentPath}")
                analyseEvaluation(experimentPath, baseline=baseline)
                processed += 1
            except:
                print(f"FAILED: {dirpath}")
                failed += 1
            finally:
                plt.close("all")                        # free the figure before the next file

    print(f"\nDone. processed={processed}, skipped={skipped}, failed={failed}")




def pruneByEntropyEps(dataFolder, threshold=0.3, dryRun=True):
    """ A tidy up function. 
    Delete run folders whose experiment.txt has entropy_eps >= threshold.
    dryRun=True only prints what would go. Returns the list of matched folders."""
    matched = []
    for dirpath, _dirnames, filenames in os.walk(dataFolder):
        for experiment in fnmatch.filter(filenames, "*experiment.txt"):
            try:
                comments = readComments(os.path.join(dirpath, experiment))
                eps = float(comments["entropy_eps"])
            except (KeyError, ValueError, OSError):
                continue                      # no key, unparseable, or unreadable -> keep
            if eps >= threshold:
                matched.append((dirpath, eps))
            break                             # one verdict per folder
    for folder, eps in matched:
        print(f"{'WOULD DELETE' if dryRun else 'DELETING'} (entropy_eps={eps}): {folder}")
        if not dryRun:
            shutil.rmtree(folder)
    print(f"\n{len(matched)} folders {'would be' if dryRun else ''} deleted.")
    return matched




def postProcessingMultipleRunsOneFigure(folders, reference, smooth=3, figsize=(5, 4.2)):
    
    
    gains = []
    foldersUsed = []         
    bestSoFar = []
    # zones = {n: [] for n in ["invalid", "lo", "mid", "hi", "over"]} # These are the "where did the evaluation spend its time" zones, i.e., invalid codes (reward < 0) 

    # edges = [(-np.inf, 0.0), (0.0, 0.50*reference), (0.50*reference, 0.95*reference),
    #          (0.95*reference, reference), (reference, np.inf)]
    edges = { "invalid": (-np.inf, 0.0), 
             "low": (0.0, 0.50*reference), 
             "mid": (0.50*reference, 0.95*reference),
             "high":(0.95*reference, reference), 
             "over": (reference, np.inf)}
    zones = {name: [] for name in edges}
    for folder in folders:
        logsInFolder = [f for f in glob.glob(os.path.join(folder, "*experiment*")) if os.path.isfile(f)]
        if not logsInFolder: continue

        df = pd.read_csv(logsInFolder[0], sep="\t", comment="#")

        if "reward" not in df.columns or len(df) == 0: continue

        grouped = df.groupby("evaluation number")["reward"]
        gains.append(grouped.last() - grouped.first())
        foldersUsed.append(os.path.basename(folder.rstrip("/\\")))
        for name, (low, high) in edges.items():
            zones[name].append(grouped.apply(
                lambda s, low=low, high=high: ((s.to_numpy() >= low) & (s.to_numpy() < high)).mean()))


        bestSoFar.append(grouped.max().cummax())
    if not bestSoFar:
        raise ValueError(f"no usable runs among {len(folders)} check the folder paths and that each contains an experiment log")
    D = pd.concat(bestSoFar, axis=1)
    G = pd.concat(gains, axis=1)
    G.columns = foldersUsed  
    Z = {name: pd.concat(v, axis=1).mean(axis=1).rolling(smooth, center=True, min_periods=1).median()
         for name, v in zones.items()}

    def band(ax, block, colour, label):
        low  = block.quantile(0.25, axis=1).rolling(smooth, center=True, min_periods=1).median()
        high = block.quantile(0.75, axis=1).rolling(smooth, center=True, min_periods=1).median()
        ax.fill_between(block.index, low, high, color=colour, alpha=0.15, linewidth=0)
        ax.plot(block.index, block.median(axis=1).rolling(smooth, center=True, min_periods=1).median(),
                color=colour, linewidth=2.2, label=label)

    figWhereSpent, whereSpent = plt.subplots(1, 1, figsize=figsize)
    figEpisodeGain, episodeGain = plt.subplots(1, 1, figsize=figsize)
    figCummulativeBest, cummulativeBest = plt.subplots(1, 1, figsize=figsize)
    figPerRun, perRun = plt.subplots(1, 1, figsize=figsize)
    whereSpent.stackplot(G.index, Z["invalid"], Z["low"], Z["mid"], Z["high"], Z["over"],
                  colors=["0.55", "#c7d9e8", ORANGE, GREEN, "#004d2e"], alpha=0.9,
                  labels=["invalid", "0-50% of reference", "50-95%", "95-100%", r">=reference"])
    whereSpent.set_ylim(0, 1)
    whereSpent.set_ylabel("Fraction of steps")
    #whereSpent.set_title("Where the episode is spent"); 
    whereSpent.legend(fontsize=FONT_SIZE, loc="lower left", ncol=2)

    band(episodeGain, G, BLUE, f"median of {G.shape[1]} runs")
    episodeGain.axhline(0, color="0.5", linewidth=0.8)
    episodeGain.set_ylabel("Reward gain")
    #episodeGain.set_title("Within-episode gain", fontsize = FIGURE_TITLE_FONT_SIZE)
    episodeGain.legend(fontsize=FONT_SIZE)

    band(cummulativeBest, D, GREEN, "median best-so-far")  
    cummulativeBest.axhline(reference, color="0.35", linestyle=(0, (4, 3)), linewidth=1.2)
    cummulativeBest.text(1, reference, f" reference {reference}", va="bottom", fontsize=FONT_SIZE, color="0.3")
    cummulativeBest.set_ylabel("reward")
    #cummulativeBest.set_title("Best code found so far")
    cummulativeBest.legend(fontsize=FONT_SIZE)    

    runGain = G.median(axis=0).sort_values()  
    x = np.arange(len(runGain))
    fraction = (runGain > 0).mean()

    perRun.axhline(0, color="0.5", linewidth=0.8)
    perRun.scatter(x, runGain.to_numpy(), s=24, edgecolor="none",
                c=np.where(runGain.to_numpy() > 0, BLUE, ORANGE))
    perRun.set_xlabel("Within-episode gain, LAST 10 evaluation")
    perRun.set_ylabel("Within-episode gain, FIRST 10 evaluations")
    #perRun.set_title(f"{fraction:.0%} of runs improve  ({int((runGain > 0).sum())}/{len(runGain)})", fontsize = FIGURE_TITLE_FONT_SIZE)
    perRun.text(0.03, 0.95,
            f"{fraction:.0%} of runs improve\n({int((runGain > 0).sum())}/{len(runGain)})",
            transform=perRun.transAxes, ha="left", va="top", fontsize=FONT_SIZE)
    #for ax in (whereSpent, episodeGain, cummulativeBest):
    #    ax.set_xlabel("Evaluation number")
    for fig in [figEpisodeGain, figCummulativeBest, figWhereSpent]:
        fig.tight_layout()

    
    return (figWhereSpent, figEpisodeGain, figCummulativeBest, figPerRun), (whereSpent, episodeGain, cummulativeBest, perRun)



def foldersFromSpreadsheet(xlsxPath, sheetName="allData", **conditions):
    """
    This function mirrors the function buildExcelRowFromComments
    and allows you to define which experiments you want to include in the analysis plot
    using parameters that show in the excel sheet.
    Folder paths (column H) of rows matching the given header conditions.
    The conditions have to be passed using dictionary unpacking so for example:
    foldersFromSpreadsheet(path, Code='9,6', **{'Freeze until ?': 20})
    """
    workBook = load_workbook(xlsxPath, data_only=True) #data only = true means that if there is a formula, it reads the result of it
    workSheet = workBook[sheetName]
    headers = {}
    for column in range(1, 24):                      # Columns A..W
        name = workSheet.cell(row=1, column=column).value
        if name:
            headers[str(name).strip()] = column
    missing = [k for k in conditions if k not in headers]
    if missing:
        raise KeyError(f"You tried to extract experiments using parameters that don't show up in the xl. Missing columns: {missing}. Columns that were available: {sorted(headers)}")

    keep = []
    for row in range(2, workSheet.max_row + 1):
        folder = workSheet.cell(row=row, column=8).value
        if not folder:
            continue
        if all(str(workSheet.cell(row=row, column=headers[key]).value).strip() == str(value).strip()
               for key, value in conditions.items()):
            keep.append(os.path.normcase(os.path.normpath(str(folder))))
    return keep

# Okabe-Ito, colourblind safe. Marker shape doubles the encoding so the figure survives greyscale printing.
SIZE_STYLES = [("#0072B2", "o"), ("#E69F00", "s"), ("#009E73", "^"), ("#CC79A7", "D"),
               ("#56B4E9", "v"), ("#D55E00", "P"), ("#000000", "X"), ("#F0E442", "*")]


def parseCodeSize(code):
    l, m = str(code).split(",")
    return int(l), int(m)


def codeSizesInSpreadsheet(xlsxPath, sheetName="allData", codeColumn=10):
    """Distinct 'l,m' strings in the Code column, ordered by number of physical qubits n = 2lm."""
    workSheet = load_workbook(xlsxPath, data_only=True)[sheetName]
    found = set()
    for row in range(2, workSheet.max_row + 1):
        value = workSheet.cell(row=row, column=codeColumn).value
        if value:
            found.add(str(value).strip())
    return sorted(found, key=lambda s: (2 * parseCodeSize(s)[0] * parseCodeSize(s)[1], s))


def withinEpisodeGains(folders):
    """Per-run within-episode gain. Rows = evaluation number, columns = run folder name."""
    gains, foldersUsed = [], []
    for folder in folders:
        logsInFolder = [f for f in glob.glob(os.path.join(folder, "*experiment*")) if os.path.isfile(f)]
        if not logsInFolder:
            continue
        dataFrame = pd.read_csv(logsInFolder[0], sep="\t", comment="#")
        if "reward" not in dataFrame.columns or len(dataFrame) == 0:
            continue
        grouped = dataFrame.groupby("evaluation number")["reward"]
        gains.append(grouped.last() - grouped.first())
        foldersUsed.append(os.path.basename(folder.rstrip("/\\")))
    if not gains:
        return pd.DataFrame()
    gainsFrame = pd.concat(gains, axis=1)
    gainsFrame.columns = foldersUsed
    return gainsFrame


def encoderUnfreezeFigure(experimentMatrix, reference):
    """
    This function is very ad-hoc, it's meant to show the results for the 6 unfreeze values {0,20,100,200,never} X seeds {	123456, 65, 67, 68, 69, 935826} X encoders {g5_mix_66-96_  "H4_s12345", "H7_s54321", "H10_s2000", "H10_s3000"}
    And plots:
     The fraction of the run's time spent on invalid codes as a function of the unfreeze time.
     experimentMatrix is a 6 (unfreeze values) X seeds X encoders dictionary, where each cell contains the path to the relevant encoder
    """
    ENCODER_COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
    SEED_MARKERS = ["o", "s", "^", "D", "v", "P"]
    edges = { "invalid": (-np.inf, 0.0), 
                 "low": (0.0, 0.50*reference), 
                 "mid": (0.50*reference, 0.95*reference),
                 "high":(0.95*reference, reference), 
                 "over": (reference, np.inf)}

    unfreezData = {}
    unfreezeArray = np.empty((5,6,4,5)) # 5 unfreez values, 6 seeds, 4 encoders, 5 regions
    for unfreezeIndex, unfreezeValue in enumerate([0,20,100,200,1000000]):
        unfreezData[unfreezeValue] = {}
        for seedIndex, seed in enumerate([123456, 65, 67, 68, 69, 935826]):
            unfreezData[unfreezeValue][seed] = {}
            #unfreezData[unfreezeValue][seed] = 
            for encoderIndex, encoder in enumerate(["H4_s12345", "H7_s54321", "H10_s2000", "H10_s3000"]):
                e = "g5_mix_66-96_"+encoder
                # Read the data into a pandas data frame
                df = pd.read_csv(os.path.join(os.environ["QECC_DATA"], experimentMatrix[seed][e][unfreezeValue]), sep="\t", comment="#")
                # Group by evaluation number
                for zone, (low,high) in edges.items():
                    df[zone] = df["reward"].between(low, high, inclusive="left") # df['reward'].apply(lambda x, low = low, high = high: (x < high) & (x >= low)) #np.where(df['reward']<= high and df['reward'] >= low, 1, 0)

                dfEvalNumber = df.groupby('evaluation number')
                zoneFraction = {}
                for zoneIndex, zone in enumerate(edges.keys()):
                    zoneFraction[zone] = df[zone].sum() / len(df)
                    unfreezeArray[unfreezeIndex,seedIndex, encoderIndex, zoneIndex] = df[zone].sum() / len(df)
                unfreezData[unfreezeValue][seed][encoder] = zoneFraction
                

    figure, axes = plt.subplots(figsize=(7.4, 4.8))

    encoders = ["H4_s12345", "H7_s54321", "H10_s2000", "H10_s3000"]
    seeds = [123456, 65, 67, 68, 69, 935826]
    x = np.arange(5) # 5 unfreeze values
    labels = ["never" if u >= 1000000 else str(u) for u in [0,20,100,200,1000000]]
    lane = (np.arange(4) - (4 - 1) / 2) * (0.62 / 4)

    zoneIndex = 0  # Index for the invalid zone
    for si in range(6):
        for ei in range(4):
            axes.scatter(x + lane[ei], unfreezeArray[:, si, ei, zoneIndex],
                        s=26, marker=SEED_MARKERS[si], color=ENCODER_COLOURS[ei],
                        edgecolor="none", alpha=0.85, zorder=2)

    axes.scatter(x, unfreezeArray[..., zoneIndex].mean(axis=(1, 2)), s=90, marker="_",
             color="0.15", linewidths=2.4, zorder=4)

    handles  = [plt.Line2D([], [], color=ENCODER_COLOURS[ei], marker="o", linestyle="none",
                       markersize=6, label=encoders[ei]) for ei in range(4)]
    handles += [plt.Line2D([], [], color="0.4", marker=SEED_MARKERS[si], linestyle="none",
                       markersize=6, label=f"seed {seeds[si]}") for si in range(len(seeds))]
    axes.legend(handles=handles, fontsize=7.5, frameon=False, ncol=2, loc="upper left")

    axes.set_xticks(x)
    axes.set_xticklabels(labels)
    axes.set_xlim(-0.55, 5 - 0.45)
    axes.set_xlabel("Encoder unfrozen after (updates)")
    axes.set_ylabel("Fraction of steps on invalid codes")
    figure.tight_layout()
    savePath = 'c:/users/omer/rlQeccPaper/art/encoder/unfreezeExperiment.pdf'
    figure.savefig(savePath, dpi=200)
    plt.show()

    
    return unfreezData                
    




if __name__ == "__main__":
    from qecc.utils import baselines
    l = 9
    m = 6
    month ="August"
    evalRolloutLength = 30
    reference = baselines[(l,m)]["reward_geometric5"]
    projectDir = os.environ.get('QECC_DATA')
    import sys
    sys.path.insert(1, projectDir)
    #from encoderUnfreezeExperiment import unfreezeMatrix
    #data = encoderUnfreezeFigure(unfreezeMatrix, reference=reference)
    #analyseEvaluation(r"C:\Users\Omer\rl-qecc-data\reinforcementLearning\2026-08-03_04-23-09_489781\experiment_6_6_seed_466555")
    #analyseEvaluation(r"C:\Users\Omer\rl-qecc-data\reinforcementLearning\2026-08-03_19-34-15_1777554\experiment_9_6_seed_999")
    
    # To crawl over the collected RL data:
    dataFolder = os.environ.get("QECC_DATA")
    crawl(dataFolder, skipProcessed = True)
    
    # To produce the time-spent figure for the paper:
    # xlsx = os.path.join(os.environ["QECC_DATA"], "parameterSweep.xlsx")
    # l = 15
    # m = 3
    # folders = foldersFromSpreadsheet(xlsx, **{"Code": f"{l},{m}", "eval_rollout_length" : evalRolloutLength, "Month created":month})#, **{"Freeze until ?": 20})
    # print(folders)
    # print(f"{len(folders)} in requested parameters")
    # input("Press any key ...")
    # figs, axes = postProcessingMultipleRunsOneFigure(folders, reference=reference)
    # savePath = f"c:/users/omer/rlQeccPaper/art/evaluation/multiple_runs_l_{l}_m_{m}_month_{month}_eval_rollout_length_{evalRolloutLength}_"
    # whereSpentPath = savePath + "where_spent.pdf"
    # episodeGainPath = savePath + "episode_gain.pdf"
    # cummulativeBestPath = savePath + "cummulative_best.pdf"
    # learningPath = savePath + "learning.pdf"
    # figs[0].savefig(whereSpentPath, dpi = 200)
    # figs[1].savefig(episodeGainPath, dpi = 200)
    # figs[2].savefig(cummulativeBestPath, dpi = 200)
    # figs[3].savefig(learningPath, dpi = 200)
    # plt.show()

    
    

    # Runs that were plotted on 16/08 using 9,6 30 eval length, month = August  ['c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_04-31-43_1700848', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_04-31-45_1700876', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_04-31-48_1700906', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_04-31-53_1700948', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_04-31-56_1701013', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_04-31-59_1701069', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_04-33-44_1228992', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_04-33-45_1229022', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_04-33-48_1229052', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_04-33-53_1229089', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_04-33-56_1229157', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_04-33-59_1229210', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_11-36-46_526674', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_11-36-46_526701', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_11-36-46_526729', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_11-36-46_526756', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_11-36-46_526783', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_11-36-46_526813', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_19-28-13_225320', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_19-28-13_225379', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_19-28-13_225405', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_19-28-13_225431', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_19-34-11_1777424', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_19-34-11_1777453', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_19-34-11_1777491', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_19-34-11_1777526', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_19-34-15_1777554', 'c:\\users\\omer\\rl-qecc-data\\reinforcementlearning\\2026-08-03_19-34-19_1777589']