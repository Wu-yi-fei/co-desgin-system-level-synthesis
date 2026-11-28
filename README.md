# System-Level Co-design of Predictive Controllers and Communication Graphs

**Yifei WU**<sup>1</sup>, **Tinashe HANDINA**<sup>2</sup>, **Yue CHEN**<sup>3</sup>, **Pengcheng YOU**<sup>4</sup>, **Zhenyi YUAN**<sup>5</sup>, and **Tongxin LI**<sup>1,2</sup>

<sup>1</sup> The Chinese University of Hong Kong, Shenzhen · <sup>2</sup> California Institute of Technology · <sup>3</sup> The Chinese University of Hong Kong · <sup>4</sup> Peking University · <sup>5</sup> The Hong Kong University of Science and Technology (Guangzhou)

Correspondence to [Tongxin Li](mailto:litongxin@cuhk.edu.cn)

[Quick start](#quick-start) · [Reproduce the paper](#reproduce-the-paper) · [Results](#results) · [Citation](#citation)

This repository contains the experiments for our paper on jointly selecting communication links and designing distributed predictive controllers. Several controllers can use the same relay link, and a prediction can travel before the disturbance occurs. We use finite-horizon system-level synthesis (SLS) to determine which signals each controller can use and how much communication is needed to match the optimal control cost with all candidate links installed.

![Greedy selection connects node 1 directly to actuator 3. Joint design uses relay 2 to reach actuators 3 and 4.](figures/shared-relay-overview.png)

*Figure 1 from the paper. With a budget of 3 and no predictions, greedy selection serves one actuator at an expected control cost of 4.325. Sharing the link from node 1 to node 2 serves both actuators and reduces the cost to 1.271.*

## Quick start

From the repository root, run the four-node example in a Python 3.12 environment:

```bash
python -m pip install -r requirements.txt
python run_experiments.py 5.1
```

Open `output/experiments_1.png` to see how prediction timing changes the first control action. The script also saves the exact rational costs in `output/shared_routes.json`.

<details>
<summary>Create a Python 3.12 environment</summary>

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

</details>

## Reproduce the paper

Run all three experiments with `python run_experiments.py`, or use a command below. Each run writes to `output/`. The scripts generate the synthetic data from the model parameters and export figures as PNG and PDF.

| Paper section and implementation | Run one experiment | Figures and numerical results |
| --- | --- | --- |
| §5.1 · [Shared routes and predictions](plot_shared_routes.py) | `python run_experiments.py 5.1` | `experiments_1.png`, `shared_routes.json` |
| §5.2 · [Performance bounds](theorem.py) and [graph search](benchmark_table_search.py) | `python run_experiments.py 5.2` | `experiments_2.png`, `experiments_3.png`, `theorem.json`, `table52a.csv`, `table52b.csv` |
| §5.3 · [Voltage regulation](run_voltage.py) | `python run_experiments.py 5.3` | `experiments_4.png`, `five_horizon50.json`, `eight_horizon50.json`, `voltage_horizon50.json`, `topology.pdf` |

Tested on macOS (Apple silicon) with Python 3.12 and the versions in [requirements.txt](requirements.txt). Section 5.2 uses Clarabel for controller synthesis. Section 5.3 uses ECOS for the five-step link ranking. Run Python with its default assertion settings to execute the numerical checks. Table 1(b) reports the median of nine timed runs on the machine executing the script.

## Results

### Shared routes and prediction timing

On the shared tree in Figure 1, both actuators receive the realized disturbance at time 4. Releasing the prediction two periods earlier moves the first nonzero action from time 4 to time 2 and reduces the expected control cost from **1.271 to 0.382** on the same graph.

![Control cost versus link budget, and the effect of prediction release time on control actions and cumulative cost](figures/experiments_1.png)

### Budget threshold and graph search

Installing all five candidate links costs **8**. Four links costing **5** preserve the same delivery times. Across four combinations of prediction timing and response bounds, enumeration of all 32 graphs confirms that 5 is the smallest budget attaining the full-graph optimal cost within an absolute tolerance of `2e-6`. The figure shows the cost of individual graphs on the left and the bounds on the best achievable cost gap at each budget on the right.

![Individual communication graphs and lower and upper bounds on the optimal control cost gap under each budget](figures/experiments_2.png)

<details>
<summary><strong>Graph search and Table 1.</strong> What does the algorithm certify at termination?</summary>

The search minimizes an upper bound on the increase in control cost. Panels (a) and (b) bracket the smallest achievable value of that bound. Panel (c) compares the selected controller's cost with the optimum at the same budget. At budget 4, pruning by the remaining budget reduces the number of search nodes from **44 to 4** with five candidate links and from **71 to 5** with six. Minimizing the upper bound selects a controller attaining the optimal cost in three of the four five-link settings. In the fourth, its excess cost is 0.001296.

![Search bounds as nodes are expanded, and the selected controller's cost above the optimum at the same budget](figures/experiments_3.png)

</details>

### Voltage regulation

The feeder experiments use 50 control steps, direct links, and locally measured disturbances. On the five-bus feeder, rational cost bounds certify that **2 → 3, 3 → 4, and 5 → 4** form the unique optimal graph among 93 affordable choices. On the eight-bus feeder, the selected 12-link controller exceeds the optimum at the same budget by at most **1.657% of its own cost**. Panel (c) compares the pointwise 90th percentile of the largest absolute bus voltage deviation on the same 400 disturbance sequences.

![Five-bus optimal graph, eight-bus cost certificate, and voltage response over 50 control steps](figures/experiments_4.png)

<details>
<summary>Eight-bus feeder and selected communication links</summary>

![Eight-bus electrical feeder and matrix of the 12 selected directed communication links](figures/topology.png)

A black entry in row *i*, column *j* denotes the installed link from bus *j* to bus *i*. The gray diagonal denotes locally measured disturbances.

</details>

## Citation

```bibtex
@unpublished{wu2026codesign,
  author = {Wu, Yifei and Handina, Tinashe and Chen, Yue and You, Pengcheng and Yuan, Zhenyi and Li, Tongxin},
  title  = {System-Level Co-design of Predictive Controllers and Communication Graphs},
  year   = {2026},
  note   = {Manuscript}
}
```
