# Tactico

An unsupervised machine learning project that analyzes match event data to discover how football teams actually play, and simulates how different tactical styles match up against each other.

If you want the full math, formulas, and statistical proofs, check out **[`METHODOLOGY.pdf`](METHODOLOGY.pdf)** or **[`METHODOLOGY.md`](METHODOLOGY.md)**.  
You can also try the **[Live Interactive Web App](https://tactico-ml.streamlit.app/)**.

---

## Why I Built This

Most football stats you see on TV don't tell the full story. A team can have 60% possession just by passing the ball back and forth between their center-backs, while another team with 60% possession is pinning their opponent inside their own box. Raw pass counts and possession percentages tell you who had the ball, but not what they were doing with it.

On top of that, slapping labels like "defensive" or "possession-based" on a team ignores context. Teams change how they play depending on whether they're winning, losing, or tied, and who they're playing against.

I wanted to see if machine learning could look at coordinate event data and figure out team playing styles on its own, without any pre-labeled tags.

---

## How It Works

1. **The Data**: I pulled event data from StatsBomb's open dataset, covering 2,651 men's professional matches (around 5,300 team performances and over 7 million events). This includes World Cups, Euros, Champions League finals, and 17 seasons of Barcelona in La Liga.
2. **Finding the Right Signals**: Instead of counting raw passes or tackles, I looked at patterns that reflect tactical intent:
   - How quickly and aggressively a team presses right after losing the ball.
   - How wide or compact they stay during long passing moves (using convex hulls).
   - How directly and quickly they move the ball forward into dangerous areas (specifically Zone 14, right in front of the penalty box).
   - How much their shape and passing break down when they're trailing compared to when they're leading.
3. **Finding the Styles (GMM Clustering)**: Using Gaussian Mixture Models, the model found that 6 main tactical styles naturally emerge from the data:
   - **High-Pressing Positional Play**: Suffocating high press, winning the ball back immediately, and holding high territory (e.g., peak Guardiola Barcelona).
   - **Dynamic Build-Up**: Fluid, multi-directional passing looking for openings.
   - **Direct Counter-Attack**: Fast, vertical transitions into open space (e.g., 2003/04 Arsenal).
   - **Patient Mid-Block**: Disciplined, medium defensive line with controlled possession.
   - **Low-Block Defense**: Sitting deep, giving up territory, and defending the box (e.g., 2015/16 Leicester).
   - **Chaos / Chasing**: What happens when a team is losing late and throws their structure out the window to chase an equalizer.
4. **Validation with 360 Tracking**: Event data only tracks who has the ball, so to make sure it wasn't misleading about off-ball structure, I validated the clusters against 584 matches that have StatsBomb 360 freeze-frame tracking. The high agreement (ARI of 0.4236) showed that event proxies actually do reflect true off-ball defensive lines and compactness.
5. **Matchup Simulation & Counter-Strategy**: I mapped out how these styles perform against each other in expected threat and territory. Using an optimizer with a realism penalty (so it doesn't just output an unrealistic 100% one-dimensional tactic), the app can calculate the best tactical blend to counter any opponent setup.

---

## What the Dashboard Does (`app.py`)

- **Team Profiler**: Look up any team and season from the dataset to see their tactical breakdown, radar charts, and how their stats rank against the rest of the database.
- **Clash Matrix**: An interactive 6x6 matchup grid showing which styles naturally counter each other.
- **Counter-Strategy Optimizer**: Pick an opponent (or load a preset like 2010/11 Barcelona or 2023/24 Leverkusen), adjust your team's sliders, and let the optimizer calculate the best tactical counter-response.
- **Pitch Visualizer**: See real pitch maps with counter-pressing recovery arrows and passing shapes from iconic matches (like the 2011 Champions League final or 2022 World Cup final).
- **Taxonomy & Dictionary**: Straightforward football explanations of each tactical style and what each metric means in a match.

---

## Quickstart

### 1. Install dependencies
```bash
git clone https://github.com/username/tactico.git
cd tactico
python -m pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## Credits

- Match event and 360 tracking data provided by **StatsBomb Open Data** under the [ODC-By v1.0](https://github.com/statsbomb/open-data) license.
- Code released under the MIT License.
