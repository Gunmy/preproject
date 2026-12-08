# DeepONets handle history through eleven modifications

DeepONets have been adapted to sequential (history) inputs in eleven recurring ways: a recurrent or state-space encoder in the branch, attention or convolution in the branch (or, more rarely, the trunk), causal masking and shift-indexed weights, a plain lag window, history fed into the trunk, extra branches for state history and exogenous inputs, set or continuous-time branches for irregular sampling, one-step maps rolled out or wrapped in a numerical integrator, latent-space rollout, a recurrent network placed after the operator, and uncertainty wrappers. This review merges four search rounds and nineteen search directions into **248 catalogue entries covering about 270 papers, theses and code repositories**; 167 entries were read in full text (54 of them with a code link), 8 more are code-only repositories, and about 68 remain abstract-only, and every entry says which. For forecasting, the dominant pattern still puts a lookback window in the branch and a time-like query (lead time, step size or horizon) in the trunk and emits all horizons in one pass; round three found the same recipe re-derived in the forecasting-methods community (Continuous Horizon Forecasting on the M-competition data), scaled to a time-series foundation model (TimeOperator, NeurIPS 2026, abstract and reviews only) and used in a thesis that forecasts 72-hour PM2.5 at 74 stations. Round four, a browser pass over IEEE Xplore plus a rerun of the benchmark queries, added five entries and lifted twelve from abstract to full text: DeepOTransformer and DeepOLSTM put a Transformer or LSTM branch over a 10-second history and the future control signals in the trunk (simulated data, DeepONet baseline undocumented); STONet (2022) is an early DeepONet-style spatio-temporal forecaster tested on WeatherBench-derived fields and real solar data; and the dengue forecaster turned out to be a 1D-CNN branch over an 8-week window, fused by cross-attention with a trunk that carries region, horizon, season and population, with MAE 113 against 147.9 for XGBoost and 312.1 for an LSTM on real surveillance data. Evidence on measured data has grown to **69 entries, 54 of them read in full or as code**, and the verdict is only slightly less negative than before: in most comparisons where a strong sequence baseline is run on the same real task the DeepONet variant is roughly tied or loses, its documented advantages are robustness to corrupted inputs and inference speed, and the two favourable tables recovered in round four (an undocumented DeepONet baseline that beats GWNet, STID and iTransformer on streaming traffic data, and a branch-trunk forecaster that beats ETS and ARIMA on 12 of 16 M-series groups by RMSE but not by sMAPE) each carry a caveat. Full texts overturned several abstract-level readings: ScaleONet's "LSTM branch" receives a length-1 sequence, the tunnel-settlement "monitoring data" are synthetic, HorizON has no lookback, four IEEE entries (Topo-DeepONet, the battery state-of-health and cell-surrogate papers, the power-system uncertainty paper) feed no history window at all, PIMMONet translates signals within one window instead of forecasting, and two entries were not DeepONets at all. Naive autoregressive rollout remains the worst performer wherever it is tested, and the gaps that matter for a real-data forecasting study (no TCN, WaveNet or reservoir branch; no DeepONet on load, ENSO, EEG, glucose or ETT-type benchmarks; no pushforward or scheduled-sampling training) were re-tested with body-text search and still hold, with one reservation: the negative for ETT, PeMS and M4 tables rests on Europe PMC, CORE and web search, because the three OpenAlex body-text queries failed twice on quota.

## Eleven mechanisms, and four places to put the history

No survey classifies DeepONets by how they handle time. The general operator-learning reviews classify by architecture family, three further surveys checked in round three have no taxonomy axis for history inputs, and the usable taxonomies come from the related-work sections of 2025-2026 primary papers such as TNO, TI-DeepONet, NCDE-DeepONet and TINO ([TNO](https://arxiv.org/html/2504.20249v1); [TI-DeepONet](https://arxiv.org/html/2505.17341v3); [NCDE-DeepONet](https://arxiv.org/html/2507.02524v1); [TINO](https://arxiv.org/html/2607.06188v1); [Dai et al. survey](https://arxiv.org/html/2601.14517)). Merging those with what the nineteen search directions found gives the classes used to organise the catalogue below.

The first group changes the encoder that reads the history. **Recurrent branches** began with S-DeepONet, which replaced the feed-forward branch by a GRU or LSTM encoder-decoder and cut error from 2.995% to 0.847% on path-dependent plasticity, at about 2.5 times the training cost and seven times the parameters ([S-DeepONet](https://ar5iv.labs.arxiv.org/html/2306.08218)). Four readouts from hidden state to branch coefficients have been used: a sequence-to-sequence decoder with a time-distributed dense layer, the last hidden state through a linear layer, a time-averaged output (state-space S4D and Mamba branches), and per-step features kept as a time-indexed branch tensor ([He et al.](https://arxiv.org/html/2311.11500v2); [Winkler & Stoll](https://arxiv.org/html/2607.23667)). Round three added a fifth: RHYME-XT's LSTM consumes a projected exogenous input sequence of arbitrary length and emits time-continuous coefficients for a learned spatial basis, and it extrapolates from a training horizon of 50 to 250 with error 0.155 against 0.71 for a DeepONet baseline ([RHYME-XT](https://arxiv.org/html/2603.17867)). **Attention and convolution** enter as self-attention over a padded sequence (QAF-DeepONet), a multi-head non-local block on a CNN branch, causal-padded 1D convolutions, U-Nets, a 3D-CNN U-Net over radar frames (GenONet), Fourier-neural-operator branches and, in the ship-motion papers, Fourier filtering and self-attention in the trunk ([QAF-DeepONet](https://arxiv.org/html/2410.24162); [Bai et al.](https://arxiv.org/html/2404.06791); [GenONet](https://arxiv.org/abs/2609.00544); [TFD](https://doi.org/10.1063/5.0234375)). A lighter alternative appeared in a TU Delft thesis: one MLP branch per sensor window with learned softmax attention between branch encoders, at 63,523 parameters ([Kielhöfer thesis](https://repository.tudelft.nl/file/File_5973ccfd-9594-445d-9278-b6841fedd4b1)). A related change replaces the branch-trunk dot product with cross-attention; in the one controlled study, per-sensor tokens with cross-attention cut classical DeepONet error by **2.4 to 28 times**, while self-attention in the branch with the dot product kept was inconsistent ([Koric et al.](https://arxiv.org/abs/2609.04407)). That study used spatial inputs, so its transfer to histories is untested. Round four added three designs on time histories. M-Deep-ONet keeps the branch but feeds it the state estimate of a GRU or LSTM "sequential observer", adds a third network that encodes the past outputs directly, and replaces the dot product by a linear output layer; against a plain DeepONet it cuts NRMSE from 15.5-18.5% to about 0.4-1.0% in distribution and from 36% to 15% out of distribution, on simulated circuits ([M-Deep-ONet](https://ieeexplore.ieee.org/document/11411731)). DeepOTransformer and DeepOLSTM encode a 10-second window of all signals with a Transformer encoder or an LSTM and multiply the result with a trunk that reads the next step's control signals ([Naka et al.](https://ieeexplore.ieee.org/document/11227965)). PIAN and its follow-up ATT-DeepONet replace both sub-networks by Transformers and feed a stack of past sensor frames to the branch (a Vision Transformer in PIAN), for present-time field reconstruction ([PIAN](https://ieeexplore.ieee.org/document/10462637); [ATT-DeepONet](https://ieeexplore.ieee.org/document/11487455)). The dengue forecaster is the one history-input model that uses cross-attention fusion on measured data, and it has no ablation against the dot product ([Vargas Erazo et al.](https://ieeexplore.ieee.org/document/11729621)).

The second group imposes structure on time. **Causality** has been enforced by zero-padding plus shift-indexed (convolution-type) weights, by per-sample branch nets gated with time-shifted step functions, and by plain masking; both the Causality-DeepONet ablation and the TINO analysis indicate that the shift structure, which also gives time invariance, matters more than the mask ([Causality-DeepONet](https://arxiv.org/pdf/2209.08397); [TINO](https://arxiv.org/pdf/2607.06188)). The tunnel-settlement model reuses the same reversed, zero-padded history as a pre-processing step ([Xu et al.](https://arxiv.org/html/2310.00057v2)). Causal loss weighting appears only inside PMNO's multistep wrapper. For explicit **memory operators** (delay, Volterra, hysteresis, fractional), round three found only three representations: the history sampled on a fixed grid in an MLP branch with time in the trunk; the memory removed analytically so that the network maps coefficients to gain kernels and receives no history at all (the Krstic-school backstepping papers, now listed as excluded); or the memory delegated to a companion model. No DeepONet carries a Volterra kernel, Mori-Zwanzig term or Preisach state inside the branch-trunk structure, and the delay-predictor papers contribute one reusable trick: rescale the history onto a unit interval and pass the delay as an extra input, so one operator serves several history lengths ([Bhan et al.](https://arxiv.org/html/2411.18964v3); [Bajraktari et al.](https://arxiv.org/html/2509.17131)). Round four adds one mechanism and confirms one absence. A heating-system paper lets the trunk output a time-varying delay tau(t) and evaluates its basis at t - tau(t), a learned time shift inside the trunk argument, on 4.5 years of plant data but with no ablation of the delay term ([Li et al.](https://ieeexplore.ieee.org/document/11689620)). The one lead that did carry a Volterra-type kernel, a lag-indexed memory kernel summed over K past states in front of a time-stepping operator, was read in full and is not DeepONet-based, so it now sits in the excluded section ([Jia et al.](https://ieeexplore.ieee.org/document/11414624)). **Irregular and variable-length histories** are handled by a neural controlled differential equation in the branch, by LSTM branches over randomly masked histories, and by permutation-invariant set or attention branches over (location, value) pairs; ON-Traffic is the one set-encoder branch applied to time-stamped observations, on simulated traffic only ([NCDE-DeepONet](https://arxiv.org/html/2507.02524v1); [B-LSTM-MIONet](https://ar5iv.labs.arxiv.org/html/2311.16519); [VIDON](https://ar5iv.labs.arxiv.org/html/2205.11404); [ON-Traffic](https://arxiv.org/html/2503.14053)).

The third group changes what is predicted and how it is advanced. **Autoregressive propagators** feed the current state into the branch and re-feed the output; **time-integrator variants** predict the time derivative and integrate it numerically; **one-shot multi-step** designs emit the whole horizon to avoid recursion; **latent** variants do any of these in an autoencoder or POD space; and a **recurrent network after the operator** post-processes a full-rollout DeepONet ([Wang & Perdikaris](https://ar5iv.labs.arxiv.org/html/2106.05384); [TI-DeepONet](https://arxiv.org/html/2505.17341v3); [MS-DeepONet](https://arxiv.org/html/2505.18008); [MITONet](https://arxiv.org/html/2502.14782); [Michałowska et al.](https://arxiv.org/html/2303.02243v3)). The latent family now also includes classical reduced dynamics: operator inference or dynamic mode decomposition fitted to a tensor-train temporal core, which are the only latent variants that report extrapolation to 1.3 to 3 times the training window, and they do it without a neural sequence model ([MF-TTOI-DeepONet](https://arxiv.org/html/2511.23037v1); [TDMD-DeepONet](https://api.crossref.org/works/10.1016/j.jcp.2025.113996)). **Uncertainty** is orthogonal to all of these: Bayesian sampling, mean-and-variance heads, randomized-prior ensembles, quantile heads and split conformal calibration have each been stacked on top of an unchanged encoder ([DeepONet-Grid-UQ](https://ar5iv.labs.arxiv.org/html/2202.07176); [Conformalized-DeepONet](https://arxiv.org/abs/2402.15406)).

Across these classes the history itself sits in one of four places. Most papers put it in the branch. TNO gives it a dedicated third "temporal branch" beside the branch for exogenous fields ([TNO](https://arxiv.org/html/2504.20249v1)). A minority put it in the trunk: a 2021 solar-thermal forecaster replaced the trunk's time coordinate by the history of the predicted quantity, a floating-structure model feeds the five most recent responses to the trunk, the ship-motion comparison feeds 20 motion points to the trunk, and an additive-manufacturing model runs ConvLSTM encoders in both trunk (temperature history) and branch (distortion history) ([Osorio et al.](https://www.osti.gov/biblio/1839596); [Cao et al.](https://ar5iv.labs.arxiv.org/html/2302.06667); [Zhao et al.](https://www.researchsquare.com/article/rs-4943577/latest.pdf); [Tian et al.](https://arxiv.org/abs/2511.13178)). The last option keeps the DeepONet history-free and adds a sequence model after it. Round four shows that the trunk need not hold a coordinate at all. DeepOTransformer and DeepOLSTM give it the next step's control signals, after preliminary tests in which temporal coordinates "provided insufficient feature representation"; the solid-oxide-fuel-cell MPC surrogate does the reverse, with planned controls in the branch and the current state plus step index in the trunk; the wind-farm margin model puts the current operating state in the trunk; and the battery-temperature PC-DeepONet runs a GRU over the window's time stamps in the trunk as well as a GRU over the measurements in the branch ([Naka et al.](https://ieeexplore.ieee.org/document/11227965); [Yang et al.](https://ieeexplore.ieee.org/document/11556727); [Pan et al.](https://ieeexplore.ieee.org/document/11695472); [Lu et al.](https://ieeexplore.ieee.org/document/11121669)).

One caution runs through the full-text round: **a "sequence" or "LSTM" label in an abstract often does not mean a recurrence over a measured history**. ScaleONet's LSTM treats the whole flattened input "as a single-step sequence" and the paper itself says it "acts as a nonlinear encoder of full input functions rather than as an autoregressive temporal model"; HorizON's "multi-horizon" output is a static descriptor in the branch with the cycle number in the trunk; MIMONet's sensor history is a 90-point vector flattened into an MLP; and "sequence-to-sequence" in the composites paper is a training layout ([ScaleONet](https://lirias.kuleuven.be/retrieve/10042a23-26eb-4811-96e1-a6a8aea490fe); [HorizON](https://arxiv.org/html/2610.36860); [MIMONet](https://arxiv.org/abs/2412.00107); [Lu et al.](https://arxiv.org/html/2303.18055)). The abstract-only entries that remain in the catalogue carry the same risk. Round four found the same pattern in five IEEE papers once their full texts were read: Topo-DeepONet maps the pre-fault state to a trajectory, the battery state-of-health model takes one cycle's feature vector, the lithium-ion cell surrogate and the power-system uncertainty model take the whole exogenous input function, and none of the four has a lookback window; PIMMONet's Bi-LSTM sits at the bottleneck of a U-Net branch that translates a 2-second signal window into pressure over the same window, which is not forecasting ([Topo-DeepONet](https://ieeexplore.ieee.org/document/11759573); [Luo et al.](https://ieeexplore.ieee.org/document/11657341); [Adesunkanmi et al.](https://ieeexplore.ieee.org/document/11544693); [Ye et al.](https://ieeexplore.ieee.org/document/10252937); [PIMMONet](https://ieeexplore.ieee.org/document/11565993)).

## For forecasting, the trunk becomes a lead-time query

In the papers that forecast from observations, the trunk rarely receives a pure spatial coordinate. It receives a time-like query, so "function evaluated at a location" becomes "forecast evaluated at a lead time". The streamflow forecaster states the reason directly: a DeepONet with time in a fixed interval "cannot be applied directly to forecasting", so it is retrained on moving-window pairs with the lookback in the branch and time within the forecast period in the trunk ([Sun et al.](https://www.osti.gov/pages/servlets/purl/2475279)). The same split appears with a step-size trunk in B-LSTM-MIONet, a post-fault time trunk in DeepONet-Grid-UQ, a lead-time trunk over radar frames in GenONet and future time in the wave-tank forecasters ([B-LSTM-MIONet](https://ar5iv.labs.arxiv.org/html/2311.16519); [DeepONet-Grid-UQ](https://ar5iv.labs.arxiv.org/html/2202.07176); [GenONet](https://arxiv.org/abs/2609.00544); [DON-WP](https://doi.org/10.1063/5.0260108)).

Round three found this recipe stated as a forecasting method in its own right. **Continuous Horizon Forecasting** writes the forecast as a sum of history-dependent coefficients times horizon-dependent basis functions, says its decoder "is the branch-trunk expansion", and tests four sequence encoders (CNN, LSTM, patched Transformer, S4) as the branch with a Fourier-plus-learned horizon basis as the trunk on 16 real M1, M3, M4 and Tourism datasets ([Wolff et al.](https://arxiv.org/abs/2611.13228)). Against the same encoder with a conventional multi-step head it wins 40 of 64 encoder-frequency pairs by a mean of 2.6%, and against recursive forecasting 58 of 64 by a mean of 19%; it wins every pair on M4 Hourly and loses all four on M4 Daily. Its result tables, read in round four, make the comparison with statistical baselines depend on the metric: with its best encoder the model beats both ETS and ARIMA on **12 of 16 dataset-frequency groups in relative RMSE** and loses on four small datasets, but on sMAPE either ETS or ARIMA is ahead on five of the six M4 frequencies, and the LSTM sMAPE columns are anomalous and should not be quoted ([Wolff et al., PDF](https://arxiv.org/pdf/2611.13228)). **TimeOperator**, accepted at NeurIPS 2026, scales the idea to a foundation model: a patched Transformer branch compresses the context and a context-adaptive, multi-basis trunk is queried at arbitrary times, so forecasting and imputation differ only in the query set ([TimeOperator](https://neurips.cc/virtual/2026/poster/155398)). Its DeepONet lineage is known only from reviewer text, no full text was read, and one search direction lists it as an unverified lead; reviewers also note that it lacks a fixed-grid baseline with the same encoder, so the gain from the operator formulation is not isolated ([OpenReview forum](https://openreview.net/forum?id=5xJlZgQDqJ)). The third new design is a master's thesis known through its code: a flattened 24-hour window of six variables, a station embedding and, optionally, a global chemical-transport forecast for the target window go into the branch, and a learnable Fourier trunk spans the 72-hour horizon ([C-DeepONet repository](https://github.com/chuyu0988/conditioned-deeponet-cams-pm25)). Round four found an earlier instance of the recipe: **STONet** (2022) follows DeepONet explicitly, with a trunk on the query point (x, t) and a branch that aggregates graph-encoded representations of 12 past steps, and it forecasts 12 steps on four WeatherBench-derived fields and a real solar-energy dataset, ranking first on 11 of 12 dataset-metric pairs against eight graph forecasters; it has no DeepONet or FNO baseline and no published venue was found ([STONet](https://arxiv.org/pdf/2204.08414v2)).

The table summarises what the verified forecasting-type designs feed where.

| Design | Branch | Trunk | Output | Example |
|---|---|---|---|---|
| Lag window, direct | Flattened lookback (plus forcings, static features) | Lead time within the horizon | Value at queried lead time | DeepONet-F streamflow; DON-WP; COVID-19 comparison; irrigation and weather repositories |
| Lag window + known future input | Flattened lookback + station embedding + exogenous forecast for the target window | Fourier basis over the horizon | 72 hourly values in one pass | PM2.5 thesis (F31) |
| Lag window, covariate trunk | 12 lagged speeds | 6 contemporaneous covariates | Next step | Traffic DeepONet |
| Sequence encoder + lead time | GRU/LSTM/Transformer/CNN over the window | Time index, step size or lead time (plus space) | Whole horizon or next state | STONe; B-LSTM-MIONet; GenONet; stock DeepONet (R12) |
| Sequence encoder + horizon basis | CNN / LSTM / Transformer / S4 encoder | Linear, Fourier and learned horizon basis | Any real-valued horizon, quantiles | Continuous Horizon Forecasting (F36) |
| Sequence encoder + future controls in trunk | Transformer encoder or LSTM over a 10-s window of all signals | Control signals for the next step (no time coordinate) | Next 1-s state, used recursively | DeepOTransformer / DeepOLSTM (R23; simulated) |
| Convolutional window + conditioning trunk, cross-attention fusion | 1D CNN over an 8-week, 56-feature window | Region embedding (graph attention), horizon, season, log-population | Negative Binomial count at horizons of 1 to 4 weeks | Dengue DeepONet-GNN (F4) |
| Graph-encoded history + space-time trunk | Graph-kernel encoding of 12 past steps, aggregated over neighbours | Query point (x, t) | 12 future steps at any node | STONet (F45) |
| Long raw window, dual operators | 1024-sample history in strided-CNN / MLP branches | Scalar time at future steps | Future observations and hidden parameter | C-PIDDONet (H11; simulated) |
| Observer + output memory | Input window, GRU/LSTM observer state and parameters in the branch; past outputs in a third network | Query time | Next value, fed back | M-Deep-ONet (R16; simulated) |
| Foundation-model operator | Patched Transformer over the context | Context-adaptive multi-basis trunk at query times | Values at arbitrary times | TimeOperator (F28; abstract and reviews only) |
| Per-sensor window branches | One MLP branch per sensor window, cross-branch attention | Time stamps of the window ("local trunk") | Value at every step of the window | Dredging thesis (A27; estimation, not forecasting) |
| Temporal branch | Exogenous fields in one branch, L past states in a second | Space-time grid | Bundle of K future fields, rolled out | TNO |
| Absolute-time trunk | Function built from scattered observations | Coordinates + calendar time features | Value at any future time | DeepONet-STEC |
| History in trunk | Driving input functions | Past outputs (with or without time) | Next value, fed back | Solar-thermal; "DeepONet with history"; ship-motion comparison |
| Future inputs in branch | Planned control or forcing sequence over the horizon (plus initial state) | Current state, or time | N-step trajectory in one pass | MS-DeepONet; Pi-DON; Causal-DeepONet; ScaleONet; SOFC DeepONet-MPC (T30) |
| Markov state map | Current state | Space only, or local time | Next state or du/dt | TI-DeepONet; PI-DeepONet time marching |

Five further observations bear on design. Absolute time in the trunk extrapolates poorly unless it is encoded periodically; the evidence favours trunks with lead time, local time or no time at all, and two round-three papers add that a plain time trunk misses periodic or abrupt dynamics unless it is given multi-scale or Fourier features ([TI-DeepONet](https://arxiv.org/html/2505.17341v3); [DeepONet-STEC](https://arxiv.org/html/2404.15284v1); [multi-scale L-DeepONet](https://arxiv.org/html/2605.30277); [Kiyani et al.](https://arxiv.org/html/2506.01976)). A separate history branch keeps state history and exogenous inputs apart, but splitting correlated inputs across MIONet-style branches is not automatically better: with two coupled load histories a single shared GRU branch gave 0.53% error against 3.81% for two branches ([Park et al.](https://arxiv.org/html/2507.03660v2)). On real vessel data a trunk that encodes each time step of a short window independently outperformed a global trunk basis over a whole trip, by the thesis author's own comparison ([Kielhöfer thesis](https://repository.tudelft.nl/file/File_5973ccfd-9594-445d-9278-b6841fedd4b1)). And covariates known in advance, which the earlier version of this review found untreated, now have two concrete placements, both in the branch: ScaleONet and Pi-DON feed the planned HVAC schedule and weather over the forecast day, and the PM2.5 thesis feeds a 72-value external forecast, which gave a larger gain (RMSE 7.35 to 6.62) than any architectural change in that project ([ScaleONet](https://lirias.kuleuven.be/retrieve/10042a23-26eb-4811-96e1-a6a8aea490fe); [C-DeepONet repository](https://github.com/chuyu0988/conditioned-deeponet-cams-pm25)). Finally, the trunk is the right home for future controls according to the one paper that tried both: the refrigerant-circuit authors report that a time-coordinate trunk "provided insufficient feature representation" in preliminary experiments and moved the next step's control signals into the trunk, though they publish no ablation ([Naka et al.](https://ieeexplore.ieee.org/document/11227965)).

## Real-data evidence grew to 69 entries, and it still shows mostly ties

Three levels of "real data" need separating. **Real inputs and real targets, read in full text or as code**: TNO forecasts E-OBS European temperature with MAE 2.68 C and the lowest error at all lead times against DeepONet baselines; B-LSTM-MIONet forecasts Ausgrid solar PV; DeepGraphONet and the plain traffic DeepONet forecast METR-LA speeds; Causal-DeepONet predicts room temperature from 11 days of HVAC logs; DeepONet-F forecasts USGS streamflow; DeepVIVONet forecasts riser strain; DeepONet-STEC forecasts GNSS slant TEC 72 hours ahead; GenONet nowcasts KNMI radar precipitation to 3 hours; Continuous Horizon Forecasting covers the M-series; the water-quality benchmark covers 482 US basins; and the ship-motion, wave-energy-converter, COVID-19, PM2.5 and tokamak entries add tank, surveillance, station and plasma data ([TNO](https://arxiv.org/html/2504.20249v1); [DeepGraphONet](https://ar5iv.labs.arxiv.org/html/2209.10622); [Yu et al.](https://www.mdpi.com/2306-5729/10/12/207); [Causal-DeepONet](https://par.nsf.gov/servlets/purl/10491592); [DeepVIVONet](https://arxiv.org/html/2501.04105); [DeepONet-STEC](https://arxiv.org/html/2404.15284v1); [GenONet](https://arxiv.org/abs/2609.00544); [Xia et al.](https://arxiv.org/html/2503.09947); [TCV surrogate](https://arxiv.org/html/2606.09487)). Round four moved six more entries into this group after full-text reads on IEEE Xplore: the dengue forecaster (Honduran surveillance counts with ERA5 climate), the stock DeepONet (Yahoo Finance), the battery-temperature PC-DeepONet (one laboratory battery), the heating-plant delay model (4.5 years of plant data at 1-minute resolution), the battery state-of-health model on the XJTU, TJU and MIT cells, and PIMMONet on MIMIC-III; it also added PIAN (a laboratory battery pack) and STONet (solar energy and WeatherBench-derived fields) ([Vargas Erazo et al.](https://ieeexplore.ieee.org/document/11729621); [Devi et al.](https://ieeexplore.ieee.org/document/11400032); [Lu et al.](https://ieeexplore.ieee.org/document/11121669); [Li et al.](https://ieeexplore.ieee.org/document/11689620); [PIAN](https://ieeexplore.ieee.org/document/10462637); [STONet](https://arxiv.org/pdf/2204.08414v2)). **Real data, abstract only**: the gas-turbine Transformer/causal-convolution DeepONet, the FMD/TFD ship-motion and DON-WP wave-tank forecasters, the stratospheric-profile model on ERA5 reanalysis, one battery state-of-health model (DOPLAX), S-DeepONet on the 3W oil-well data, and a workshop comparison on Argo floats. **Real inputs with simulated targets**: Causality-DeepONet (recorded earthquakes, simulated building), TRON and STONe (neutron monitors, simulated dose fields) and, after correction, the diesel-engine model (measured engine inputs, Simulink targets) ([Kumar et al.](https://ar5iv.labs.arxiv.org/html/2304.00567)).

Titles and abstracts mislead in both directions. "Real-time response of floating offshore structures" uses simulations only; DeepONet-Grid-UQ mentions phasor measurements only as motivation; MITONet trains on solver output; and the multi-fidelity tunnel-settlement paper, classed as real monitoring data in the earlier version of this review, generates its "monitoring" values by scaling held-out simulations and adding noise ([Cao et al.](https://arxiv.org/pdf/2302.06667); [MITONet](https://arxiv.org/html/2502.14782); [Xu et al.](https://arxiv.org/html/2310.00057v2)). Real-data forecasters also tend to avoid long autonomous rollout: they predict a bundled horizon directly or re-feed fresh observations, as DeepGraphONet does ([DeepGraphONet](https://ar5iv.labs.arxiv.org/html/2209.10622)). Much real-data use in 2025-2026 preprints is state estimation or reconstruction from an instantaneous measurement vector (the tokamak surrogate, MIMONet, the dredging soft sensor) and not multi-step forecasting from a measured history. The round-four IEEE reads fit that pattern: the battery-temperature model, PIAN and PIMMONet estimate a present-time quantity from a short window, and the wind-farm margin model, whose abstract did not say, nowcasts an unmeasured quantity on data that appear to be synthetic ([Pan et al.](https://ieeexplore.ieee.org/document/11695472)).

Head-to-head results on measured data are the core evidence, and round three roughly doubled them. On **482 US basins over 37 years**, LSTM, DeepONet and Informer reach median KGE of 0.94 / 0.93 / 0.94 for water temperature and 0.80 / 0.79 / 0.79 for dissolved oxygen, with LSTM ahead on weathering variables (0.62-0.76 against 0.57-0.73), while DeepONet is the most robust to outliers, noise and adversarial perturbation (slope -0.2 against -0.6 for LSTM under feature noise); the DeepONet appears to have received same-day forcings while the other two received 365-day windows, so the ranking partly reflects input design ([Xia et al.](https://arxiv.org/html/2503.09947)). On three continual traffic and air-quality benchmarks, a generic DeepONet baseline is level with FNO (MAE 13.96 against 14.68 on PEMS-Stream; 20.78 against 20.37 on AIR-Stream) and behind the purpose-built operator (11.30; 20.06). The full table, read in round four, shows more: by average MAE the DeepONet is the **second-best of 13 baselines on both traffic streams**, behind only an online-adaptation method, and third on air quality, and it beats GWNet, STID and iTransformer on all three streams by 4.8 to 12.9 MAE points. Two caveats limit the reading: on PEMS-Stream its MAPE (24.61%) is worse than that of every continual-learning baseline, and the paper documents no DeepONet configuration at all beyond saying that the operator baselines "are trained on fixed meshes" ([STFO](https://arxiv.org/pdf/2609.31325)). On Honduran dengue surveillance data the DeepONet-GNN reaches **MAE 113.0 cases per week against 147.9 for XGBoost**, 185.7 for a random forest and 312.1 for a two-layer LSTM given the same 56 features, with a single training seed, 24 months of data and a per-horizon table that does not match the headline figure ([Vargas Erazo et al.](https://ieeexplore.ieee.org/document/11729621)). On the M-series the branch-trunk Continuous Horizon model beats ETS and ARIMA on 12 of 16 groups by relative RMSE, loses on four small datasets, and is behind one of them on sMAPE for five of the six M4 frequencies ([Wolff et al., PDF](https://arxiv.org/pdf/2611.13228)). STONet beats eight graph forecasters on three of four WeatherBench-derived fields and on solar energy (temperature MAE 0.897 K against 1.169 K for the best baseline), with no operator baseline in the table ([STONet](https://arxiv.org/pdf/2204.08414v2)). On METR-LA the plain DeepONet reaches R2 0.9172 against 0.9137 for a Transformer, and on the simulated counterpart an LSTM is slightly ahead ([Yu et al.](https://www.mdpi.com/2306-5729/10/12/207)). On ship motion the full text qualifies the abstract's "ten times better than LSTM": the DeepONet wins on roll and heave (heave MSE 1.889e-2 against 2.290e-1 at 20 steps) but the **LSTM wins on pitch** at 5 and 20 steps, on regular-wave tank tests with a 0.25 s horizon ([Zhao et al.](https://www.researchsquare.com/article/rs-4943577/latest.pdf)). On one global COVID-19 series neither model dominates: DeepONet is better with a 120-day window (6.2% against 15.7%) and the LSTM with a 100-day window (10.3% against 16.1%) ([Guo et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10486679/)). In the unreviewed code projects, a DeepONet beats a CNN given identical inputs for PM2.5 (6.62 against 6.92), is at parity with a fully connected net for daily temperature (0.133 against 0.136), and **loses to a residual MLP for soil moisture at every horizon** (1.21 against 0.95) ([C-DeepONet repository](https://github.com/chuyu0988/conditioned-deeponet-cams-pm25); [weather repository](https://github.com/lix7751/DeepONet-Weather-Forecasting); [irrigation repository](https://github.com/JustARandomBadDev/deeponet-irrigation-gpu)). When seven model families were screened for forecasting a real thermal-hydraulic loop from 60 s histories, a temporal FNO was selected and the DeepONet was not retained; on wearable blood-pressure data a plain DeepONet (correlation 0.579) is clearly below the temporal network it is used to teach (0.725) ([Lim et al.](https://arxiv.org/html/2606.03321); [Chappell et al.](https://arxiv.org/html/2509.17293)). On the 3W oil-well data S-DeepONet does not beat GRU or 1D-CNN classifiers ([de Andrade](https://doi.org/10.29327/1989232.26-247)). The wins claimed over LSTM on wave elevation, solar-thermal state of charge and a gas-turbine compressor are authors' own comparisons known from abstracts ([DON-WP](https://doi.org/10.1063/5.0260108); [Osorio et al.](https://www.osti.gov/biblio/1839596); [Wei et al.](https://doi.org/10.1115/gt2024-124689)). Three tables read in round four should not be used as evidence either way. The stock DeepONet reports the identical RMSE of 3.84 on Apple shares and on the Nifty 50 index, against 5.27 and 13 for an LSTM, which is implausible for assets whose price levels differ by about two orders of magnitude; the wind-farm model's MLP, LSTM and PI-DeepONet baselines all sit at R2 of about -6, which points to baselines evaluated without adaptation and not to weaker architectures; and the heating-plant forecaster is compared only with two non-operator methods ([Devi et al.](https://ieeexplore.ieee.org/document/11400032); [Pan et al.](https://ieeexplore.ieee.org/document/11695472); [Li et al.](https://ieeexplore.ieee.org/document/11689620)). The battery-temperature PC-DeepONet does beat a plain GRU of the same size on its laboratory cell, by the authors' figures, after training on a single drive-cycle run ([Lu et al.](https://ieeexplore.ieee.org/document/11121669)).

Two simulated comparisons explain when the plain design is enough. On hysteresis and delay problems where whole input waveforms are drawn from a function space, an MLP branch on the sampled waveform beats recurrent models outright: relative L2 5.93e-2 for DeepONet against 7.89e-1 for LSTM and 7.99e-1 for GRU on piezoelectric hysteresis, although an FNO is ten times better still (5.62e-3) ([Chandra et al.](https://repository.tudelft.nl/file/File_237bd30e-e0b5-4cf6-9ce3-4c0e90634250)). On the delay predictor, adding a GRU to the DeepONet did not help and overfitted, and the FNO was again best (1.53e-4 against 4.16e-4) ([Bhan et al.](https://arxiv.org/html/2411.18964v3)). The recurrent-branch successes in the catalogue are on long load histories with full-field outputs. Round four adds two authors' own simulated comparisons in which a history-input variant beats plain sequence models, and one neutral benchmark in which the plain design fails. M-Deep-ONet reaches 0.75% and 0.48% NRMSE on its two in-distribution sets against 21.8% and 17% for a GRU, 20.8% and 16.2% for an LSTM and 15.5% and 18.5% for a plain DeepONet, and 14.9% out of distribution against 21%, 22.1% and 36%, with fewer parameters than the recurrent baselines ([M-Deep-ONet](https://ieeexplore.ieee.org/document/11411731)). DeepOTransformer and DeepOLSTM beat a plain LSTM, a plain Transformer and a standard DeepONet on most variables of two refrigerant-circuit datasets (for example 0.054 kW against 0.151, 0.217 and 0.144 on one condenser), but the DeepONet baseline's inputs are not described and no ablation separates the sequence encoder from the control-signal trunk ([Naka et al.](https://ieeexplore.ieee.org/document/11227965)). In a neuronal-dynamics benchmark that puts a 3,000-sample current waveform into an MLP branch, a 2M-parameter vanilla DeepONet reaches 23-25% relative L2 against 1-2% for an FNO and barely places spikes under Poisson input ([Wang & Lu](https://ieeexplore.ieee.org/document/11635332)).

## Naive rollout drifts, and several fixes underdeliver

The negative results are quantitative and worth as much as the positive ones. A full-rollout DeepONet loses accuracy as soon as it leaves the training window, and an autoregressive DeepONet accumulates error past 100% relative L2 on standard PDEs: on 1D Burgers the final-time error is **1.72 for the autoregressive DeepONet, 0.33 for full rollout and 0.046 for TI-DeepONet**, which predicts the time derivative and integrates it ([TI-DeepONet](https://arxiv.org/html/2505.17341v3)). A geometry-aware DeepONet with about 5% single-step error drifts to about 55% by step 60, and stacking 4, 8 or 16 past frames only delayed the growth by a few steps ([Rabeh et al.](https://arxiv.org/html/2512.04434)). An independent NeurIPS 2025 benchmark places a lag-window DeepONet second of 13 on Lorenz but near zero on Kuramoto-Sivashinsky, and the seismic counterpart reports scores near or below the zero baseline on real distributed-acoustic-sensing data ([CTF](https://arxiv.org/html/2510.23166v4); [Seismic CTF](https://arxiv.org/html/2512.19927)). A Gray-Scott benchmark read in round four uses the DeepONet only with a one-frame window, reports growing rollout error for it and for a U-Net, and leaves it out of the ten-frame experiments; its tables are internally inconsistent and are indicative at best ([Lai & Song](https://ieeexplore.ieee.org/document/11355409)).

Round three added a dozen more. CFDBench finds "severe error accumulation" in three autoregressive DeepONet variants trained with teacher forcing, which end "at best slightly better than the identity transformation" ([CFDBench](https://arxiv.org/html/2310.05963v2)). A gradient-trained one-step DeepONet embedded in Newton-Krylov analysis produced spurious bifurcation branches where a random-feature variant reached machine precision ([Fabiani et al.](https://arxiv.org/html/2505.02308v2)). Iterating a chemistry emulator 1,000 times loses mass conservation, and a second emulator drifted to 600 K against a 300 K reference until a timescale-based update rule was added ([van de Bor et al.](https://arxiv.org/html/2503.10736); [Ono & Sugimura](https://arxiv.org/html/2508.16114)). A set-encoder DeepONet used as a traffic baseline shows 31-fold error growth over eight rollout steps ([DETNO](https://arxiv.org/abs/2508.19389)). With the input signal in a plain branch, a DeepONet battery surrogate is accurate for constant current (1.0%) and fails on pulse trains (42%), though with a fifth of the FNO's training data ([Panahi et al.](https://arxiv.org/html/2508.08087v1)); a single physics-informed DeepONet over three laser tracks loses to a chain of sequential PINNs (6.81% against 2.49%) ([Safari & Wessels](https://arxiv.org/html/2502.01820)); an autoregressive MIONet is the worst baseline on ERA5 with missing data (0.0487 against 0.0122) ([LANO](https://arxiv.org/html/2601.15547)); and on Volterra-type stochastic dynamics a DeepONet fits 100 training paths (0.003) but generalises poorly (0.2) ([Bergerhausen et al.](https://arxiv.org/html/2407.19557v2)). The GRU-branch S-DeepONet is also the most exploitable of four operator models under sparse adversarial input perturbations (94.5% attack success against 25.2% for POD-DeepONet) ([Roy et al.](https://arxiv.org/html/2603.22525)). One counter-signal exists: in a single-author stress test the DeepONet-style model degrades less under rollout-horizon shift than FNO (degradation factor 0.71 against 1.45 on nonlinear Schroedinger) despite a worse in-distribution fit ([Shikhman](https://arxiv.org/html/2601.11428)).

Several proposed remedies come with caveats from their own authors or reviewers. A recurrent network bolted onto a frozen DeepONet gives "little benefit" in extrapolation; only joint training helps ([Michałowska et al.](https://arxiv.org/html/2303.02243v3)). DON-LSTM does not consistently beat vanilla models without low-resolution pre-training data, and its ICLR 2024 submission was rejected with reviewers noting that long-sequence stability "is not demonstrated" ([DON-LSTM](https://arxiv.org/html/2310.02491); [OpenReview](https://openreview.net/forum?id=nZ7rpEp6wj)). GraphDeepONet was likewise rejected at ICLR 2024 and accepted only as a workshop poster ([OpenReview](https://openreview.net/forum?id=u7LFI98JI6)). TRON's LSTM-branch operator is beaten by a per-point quadratic regression on its headline task ([TRON](https://arxiv.org/html/2506.12045v3)). Recurrent and state-space branches beat a one-shot DeepONet on an oscillatory wake but lose on a smooth film flow ([Winkler & Stoll](https://arxiv.org/html/2607.23667)). TINO's time-invariance prior hurts on a causal but time-varying problem ([TINO](https://arxiv.org/html/2607.06188v1)). GRU branches are locked to their training time grid, which motivated the NCDE branch and a time-trunk MIONet ([NCDE-DeepONet](https://arxiv.org/html/2507.02524v1); [Ahmed et al.](https://arxiv.org/html/2505.07090v1)). Chaining the diesel-engine model window to window roughly doubles its error, and test-time adaptation on a sparse measurement plane fixes the flow in that plane but not 6 mm away ([Kumar et al.](https://ar5iv.labs.arxiv.org/html/2304.00567); [Hoffmann et al.](https://arxiv.org/html/2609.20857)). None of the recurrent-versus-feed-forward comparisons is parameter-matched, so part of the S-DeepONet gain may be capacity.

The remedies with support on branch-trunk models are time-derivative output with an embedded integrator, training on the model's own outputs (horizon curricula, fine-tuning after teacher forcing, DAgger-style aggregation), temporal bundling, monitoring a residual to hand over to a classical solver, embedding the one-step map in Newton-Krylov or projective integration, projection onto invariants, and fitting classical latent dynamics ([PITI-DeepONet](https://arxiv.org/html/2508.05190); [Moya et al.](https://arxiv.org/html/2301.12538); [ANCHOR](https://arxiv.org/html/2512.19643); [Cardoso-Bihlo & Bihlo](https://doi.org/10.1016/j.neunet.2024.106826)). The standard tricks of the wider neural-PDE literature are absent: across arXiv, OpenAlex and twelve web searches, **no DeepONet paper names the pushforward trick, scheduled sampling or noise injection as its rollout-stabilisation method**; the nearest instance in the catalogue is annealed Gaussian noise on one input in the seismic TI-DeepONet paper. The one controlled comparison of teacher forcing, input noise, horizon curricula and scheduled-sampling-style schedules was read in full and is FNO-only; its finding that a smooth loss-weight schedule over rollout steps cuts error by up to 62.5% while curricula moving toward teacher forcing hurt has not been repeated on a DeepONet ([Coker et al.](https://www.iccs-meeting.org/archive/iccs2026/papers/167840206.pdf)). All of this evidence is on simulated data, and no independent replication of the TI-DeepONet or TNO claims was found.

## Which gaps were re-tested and hold, and which are partly filled

The earlier version of this review listed gaps from title-and-abstract matching. Round three re-tested them with body-text search of OpenAlex across fifteen application-domain groups, Europe PMC full-text search, per-term arXiv queries, GitHub and OpenReview. **Gaps that were re-tested and still hold.** No DeepONet uses a WaveNet-style, PatchTST- or Informer-style, xLSTM or reservoir branch on a time history (bidirectional LSTMs do appear, inside the hybrid branches of A7, A8 and R11): the single echo-state lead (ESN-DeepONet) has no retrievable abstract, the single TCN paper (P-DeepGKAN) is embargoed until 2028, and the only dilated causal convolution branch mentioned anywhere is an ablation in an unpublished repository ([Crossref record](https://api.crossref.org/works/10.1016/j.probengmech.2026.103894); [UEA repository](https://ueaeprints.uea.ac.uk/id/eprint/102337); [traffic-surrogate-rl](https://github.com/LejunZhou/traffic-surrogate-rl)). No DeepONet or explicitly branch-trunk model was found on electric load, electricity price, smart-meter data, ENSO or climate indices, EEG, glucose, tide gauges, wind-power SCADA or ground-station solar data; body-text matching multiplied the hit counts to between 9 and 94 works per domain, but the added works cite DeepONet in related work while using other models ([OpenAlex API](https://api.openalex.org/works?filter=title_and_abstract.search:deeponet&per-page=1&select=id)). No DeepONet row was found for ETT, Electricity, Weather, Traffic, Exchange, ILI, PEMS04/08, PeMS-Bay, M4 against N-BEATS or N-HiTS, or global ERA5 forecasting; operator-learning papers that use those benchmarks are FNO-, Koopman- or INR-based, and two of them include DeepONet in their simulated-PDE tables and drop it from their real-data tables ([KRNO](https://proceedings.mlr.press/v267/dama25a.html); [SKNO](https://arxiv.org/abs/2505.11766)). WeatherBench is the one benchmark family that changed in round four: STONet, a DeepONet-style model under another name, uses four WeatherBench-derived fields, though at 12-step horizons against graph forecasters and not in a standard WeatherBench comparison ([STONet](https://arxiv.org/pdf/2204.08414v2)). **The evidence for this negative is weaker than planned.** The three OpenAlex body-text queries that would test it directly (the ETT / Informer / PatchTST family; the PEMS / METR-LA / M4 / N-BEATS family; WeatherBench / ERA5) failed on the shared daily quota in round three and again, with HTTP 429, in round four. The statement therefore rests on Europe PMC full-text search (2, 0 and 7 hits, none a DeepONet on a forecasting benchmark; Europe PMC indexes mostly biomedical and open-access journal papers), a CORE metadata search (its public endpoint cannot search full text) and web searches. It is fair to write that no such row was found, not that none exists ([OpenAlex API](https://api.openalex.org/works?filter=fulltext.search:deeponet%20AND%20ETTh1&per-page=200)). No pushforward, scheduled-sampling or noise-injection training has been applied to a DeepONet rollout, no DeepONet is combined with SINDy or a Koopman lifting, and no rollout or latent-dynamics DeepONet is trained on measured data. No DeepONet uses an explicit causal attention mask or per-window normalisation of the lookback, and the one real sensor-outage study used mean imputation ([TRON](https://arxiv.org/html/2506.12045)).

**Gaps that are now partly filled.** A comparison of several branch encoders under the same trunk and fusion on real forecasting data exists in Continuous Horizon Forecasting (CNN, LSTM, Transformer and S4 on the M-series). The paper frames it as output strategy per encoder, but its per-encoder tables were read in round four: by relative RMSE the best branch is the LSTM on 4 of 16 groups, the CNN on 5, S4 on 6 and the Transformer on 1, so no encoder dominates and the Transformer branch is the weakest overall (a count made from the table by the note-taker, not by the authors); STONe remains the only other such comparison, with simulated targets ([Wolff et al., PDF](https://arxiv.org/pdf/2611.13228)). **A Transformer branch on a time history**, which earlier rounds found only in STONe, in this preprint and in TimeOperator's abstract, now has three peer-reviewed IEEE instances: DeepOTransformer (IJCNN 2025; simulated CAE data, DeepONet baseline undocumented, no ablation) and the Vision-Transformer-branch battery papers PIAN (IEEE TII 2024; real laboratory data, present-time reconstruction, no DeepONet or sequence baseline) and ATT-DeepONet (CAC 2025; simulated). None of the three forecasts measured targets, so the gap is narrowed and not closed ([Naka et al.](https://ieeexplore.ieee.org/document/11227965); [PIAN](https://ieeexplore.ieee.org/document/10462637); [ATT-DeepONet](https://ieeexplore.ieee.org/document/11487455)). A standard forecasting benchmark now has a branch-trunk model (M4 through Continuous Horizon Forecasting; GIFT-Eval through TimeOperator), but neither carries the DeepONet name and neither is ETT-type; on M4 the comparison with ETS and ARIMA depends on the metric, and no N-BEATS, N-HiTS or OWA figure is reported. A transformer-class baseline with reported numbers on real data exists (Informer in the water-quality benchmark), with the input-window caveat above. Lookback length on real data has one small study (window sizes 60 to 140 days on a single COVID-19 series, with no monotone trend) beside TRON's flat result. A set encoder over time-stamped, irregular observations exists (ON-Traffic) and an OpenReview submission describes an operator-RNN encoder for sparse irregular observations, both on simulated data ([ON-Traffic](https://arxiv.org/html/2503.14053); [RLNO forum](https://openreview.net/forum?id=QIsnwejVYE)). Soft sensing on plant data has one unreviewed thesis, and covariates known in advance have the two branch placements described above. What remains entirely open is the experiment a thesis could run: MLP, recurrent and attention branches compared under one lead-time trunk on the same measured dataset, with a lookback ablation, per-encoder numbers, a plain-DeepONet baseline whose configuration is written down, and a PatchTST-class baseline.

## Overview table of all catalogued papers

IDs point to the catalogue entries. Data: Sim = simulated or synthetic; Real = measured targets; Real-in = real inputs with simulated targets; Rean. = reanalysis; n/f = not found. Access: FT = full text; FT+C = full text plus a code link; Abs = abstract only; Snip = search snippet or metadata only; Code / README = code repository read, no paper. Peer-reviewed: Y, N (preprint, thesis or code), ? (not found or notes conflict; see the entry). Rows whose cells say "corrected" were changed in round three after a full-text read. IDs R21-R22, A27-A29, C18-C28, M15-M19, V12-V13, T31-T51, L8-L14, P6 and F22-F44 are new in round three; L6 is retired. IDs R23, A30-A31, H11 and F45 are new in round four (D16 to D19), and the rows for R12, R16, A8, A18, C17, M12, T21, T29, T30, U8, F1, F2, F4, F13, F14, F18, F21 and F37 were changed in round four after IEEE Xplore or arXiv PDF reads. "FT (partial)" on those rows means the body was read in part; tables on IEEE Xplore are images, and values read from screenshots are marked as such in the entries.

| ID | Paper (short title) | Year | Modification type | Data | Access | Peer rev. |
|---|---|---|---|---|---|---|
| R1 | S-DeepONet | 2023 | GRU/LSTM branch | Sim | FT+C | Y |
| R2 | S-DeepONet transient vector fields | 2024 | GRU branch, time-indexed output | Sim | FT+C | Y |
| R3 | Advanced DeepONets for multiphysics (casting, AM) | 2024 | GRU branch, two histories | Sim | FT | ? |
| R4 | Sequential DeepONets for plastic / thermo-viscoplastic behaviour | 2026 | GRU branch vs S-NOT | Sim | Abs | Y |
| R5 | S-DeepONet + video diffusion refinement | 2025 | GRU branch + diffusion residual | Sim | FT | N |
| R6 | TRON | 2025 | LSTM/GRU branch, multi-sensor window | Real-in + Real | FT+C | N |
| R7 | STONe | 2025 | GRU/LSTM/Transformer branch, 180-step output | Real-in | FT | N |
| R8 | R-DeepONet (score-filter data assimilation) | 2026 | LSTM branch, one-step | Sim | FT+C | N (journal per repo README, unconfirmed) |
| R9 | No Free Lunch (GRU/S4D/Mamba-DON) | 2026 | Recurrent/state-space branch, latent rollout | Sim | FT | N |
| R10 | ScaleONet | 2025 | LSTM branch fed a length-1 sequence of future drivers (no lookback; corrected), timestamp trunk | Sim | FT | Y |
| R11 | Stratospheric temperature profiles (LSTM/BiLSTM-DeepONet) | 2024 | LSTM/BiLSTM + three sub-networks | Rean. (ERA5) | Abs | Y |
| R12 | Multi-horizon stock forecasting DeepONet | 2025 | LSTM branch over a 30-day window, dense trunk, 10-day direct output | Real (Yahoo Finance) | FT | Y (conf.) |
| R13 | GS-PI-DeepONet (tidal river networks) | 2026 | LSTM branch + GCN trunk | Sim | FT | Y |
| R14 | DeepONet-SHRED-ROM | 2026 | LSTM sensor-history encoder | Sim | FT | N |
| R15 | Cycle-consistent mooring tension | 2026 | Stateful LSTM branch, forward/backward pair | Sim | FT | Y (workshop) |
| R16 | M-Deep-ONet (circuits) | 2025 | GRU/LSTM observer feeding the branch + separate memory-encoder network for past outputs, linear fusion, autoregressive rollout | Sim | FT | Y (conf.) |
| R17 | LED-Net (wave excitation force) | 2026 | LSTM-enhanced DeepONet | Sim | Abs | Y |
| R18 | S-DeepONet on 3W oil wells | 2026 | GRU branch, classification | Real | Abs | ? |
| R19 | DeepONet-LSTM output-feedback control | 2026 | LSTM beside DeepONet encoder | Sim | FT+C | N |
| R20 | ThermoDT project page (not a paper) | n/f | LSTM branch | Real | page | N |
| R21 | traffic-surrogate-rl (code) | n/f | GRU branch over inflow histories (dilated causal conv as ablation), bootstrap ensemble | Sim | README | N (code only) |
| R22 | Adversarial attacks on S-DeepONet and other operator twins | 2026 | GRU branch over a spatial profile; robustness test | Sim | FT | N |
| R23 | DeepOTransformer / DeepOLSTM (refrigerant circuits) | 2025 | Transformer-encoder or LSTM branch over a 10-s window, future controls in trunk, recursive 1-s steps | Sim | FT | Y (conf.) |
| A1 | S-NOT | 2025/2026 | GRU + self-attention, cross-attention fusion | Sim | FT+C | ? (conflict) |
| A2 | Gas-turbine Transformer + causal convolution DeepONet | 2026 | Transformer trunk, causal-conv branch | Real | Abs | Y |
| A3 | CLT financial model | 2024 | Transformer+CNN branch, LSTM trunk, concat fusion | Real | FT | Y |
| A4 | QAF-DeepONet | 2024 | Self-attention branch, quantiles, conformal | Sim | FT | ? (conflict) |
| A5 | Unsteady flow DeepONet (Bai et al.) | 2024 | CNN + non-local attention branch, rollout | Sim | FT | ? (conflict) |
| A6 | Survival DeepONet | 2025 | Causal-padded 1D CNN branch | Sim + Real | FT | N |
| A7 | BP-DeepONet | 2024 | Conv ResNet + BiLSTM branch | Real | FT | N |
| A8 | PIMMONet | 2026 | U-Net-type 1D CNN branch with Bi-LSTM bottleneck, (x, t) trunk; same-window signal translation, not forecasting | Real | FT (partial) | Y (conf.) |
| A9 | P-DeepGKAN | 2026 | TCN + GRU + KAN | Sim (+ experimental comparison) | Abs | Y |
| A10 | DVL-DeepONet | 2026 | 1D CNN branch, product + MLP head | Real | FT+C | Y |
| A11 | FMD (ship motion) | 2024 | Fourier-filter trunk | Real | Abs | Y |
| A12 | TFD (ship motion) | 2024 | Self-attention trunk | Real | Abs | Y |
| A13 | Cascade FNO-DeepONet (floating PV) | 2026 | FNO branch, cascaded trunk | Sim | Abs | Y |
| A14 | FNO-DeepONet (wave gauges) | 2026 | Temporal FNO branch | Real | Abs | N |
| A15 | MIONet-ATT | 2025 | Attention-fused branches | Sim | FT | Y |
| A16 | ONET (battery SOH) | 2026 | Sequence in trunk, attention fusion | Real | FT | Y |
| A17 | SWIN-DeepONet | 2026 | Swin Transformer branch, rollout evaluation | Sim | Abs+C | Y (workshop) |
| A18 | Topo-DeepONet | 2026 | Graph-attention encoder before an MLP branch; pre-fault state -> trajectory, no history input | Sim | FT (partial) | Y (conf.) |
| A19 | LOCA | 2022 | Coupled attention fusion | Sim + Real | FT+C | Y |
| A20 | Disentangling Attention in Deep Operator Learning | 2026 | Tokens + cross-attention ablation | Sim | FT | N |
| A21 | T-DeepONet variants | 2025 | Cross-conditioning, no attention | none (physics) | FT | N |
| A22 | Multi-Resolution Transformer DeepONets | 2026 | Perceiver + cross-attention decoder (non-sequential) | Sim | FT+C | N |
| A23 | NOMAD | 2022 | Nonlinear decoder fusion | n/f | Abs | Y |
| A24 | HyperDeepONet | 2023 | Hypernetwork fusion | n/f | Abs | Y |
| A25 | Modified DeepONet (improved architectures) | 2022 | Early fusion encoders | Sim | Abs+C | Y |
| A26 | FiLM-conditioned neural operators | 2026 | FiLM fusion | n/f | Abs | ? |
| A27 | Dredging loss-parameter MIONet (Kielhöfer, MSc thesis) | 2025 | Per-sensor window branches with cross-branch attention, time-stamp trunk | Real + Sim | FT | N (MSc thesis) |
| A28 | DeepOFormer | 2025 | Transformer encoder on tabular features in the branch (not a time history) | Real | FT | Y (conf.) |
| A29 | FastDON (Fastformer-DeepONet; code) | n/f | Additive attention over a delay embedding before the branch, step-index trunk | Sim | Code | ? (code; paper not located) |
| A30 | PIAN (battery-pack temperature field) | 2024 | ViT branch over past sensor frames, Transformer trunk, physics + adversarial loss; current-time reconstruction | Real | FT (partial) | Y |
| A31 | ATT-DeepONet (battery-module temperature field) | 2025 | Transformer branch over past sensor readings + operating variables, per-step products concatenated; reconstruction | Sim | FT | Y (conf.) |
| C1 | Causality-DeepONet | 2024 | Zero-padding + shift-indexed weights | Real-in | FT | Y |
| C2 | Causal-DeepONet | 2023 | Time-gated branch nets, root net | Real | FT | Y |
| C3 | TINO / TrTINO / TC-DeepONet | 2026 | Time-delay convolution branch, masking | Sim | FT | N |
| C4 | Model-free physics-informed DeepONet (Sun & Li) | 2026 | Inputs up to query time | Sim | FT | N |
| C5 | Hybrid microscale model (Jeyaraj et al.) | 2025 | Internal variables carried between steps | Sim | FT+C | ? |
| C6 | Bi-fidelity DeepONet for hysteretic systems | 2023 | Memory in low-fidelity model | Sim | FT | ? |
| C7 | Magnetic hysteresis with neural operators | 2024 | Full waveform in branch (no memory) | Sim (calibrated) | FT+C | ? (conflict) |
| C8 | Dynamic hysteresis of grain-oriented steel | 2025 | Full period in branch | Real | FT | ? |
| C9 | Piezoelectric dynamics | 2024 | Whole voltage waveform in an MLP branch; vs FNO, LSTM, GRU | Sim | FT | Y |
| C10 | Interpenetrating phase composites | 2023 | Whole 101-point strain history in an MLP branch ("sequence-to-sequence" is a training layout) | Sim | FT | ? |
| C11 | Natural hazards DeepFNOnet | 2025 | Full excitation in branch + FNO | Sim | FT+C | Y |
| C12 | FExD | 2025 | Branch modulates trunk layers | Sim | FT | N |
| C13 | Li-ion battery operator networks (Zheng et al.) | 2023 | Current profile -> voltage | n/f | Abs | Y |
| C14 | Backstepping control with recycle and delay | 2024 | Delay-system kernel operator | Sim | Abs | Y |
| C15 | Predictor feedback for delay systems | 2025 | Control history over the delay window in the branch; DeepONet vs FNO vs GRU hybrids | Sim | FT+C | Y |
| C16 | Multifidelity DeepONet closure | 2023 | In-the-loop closure | Sim | Abs | Y |
| C17 | Heating-system time-varying hysteresis | 2026 | Learned time delay tau(t) inside the trunk argument + heat-load forecast | Real | FT | Y (conf.) |
| C18 | Fractional-order discovery with a DeepONet derivative estimator | 2026 | Noisy trajectory -> fractional derivative, feeds SINDy | Sim | FT (partial) | N |
| C19 | BubbleOKAN | 2025 | Pressure history -> radius response | n/f | Snip | Y |
| C20 | Multi-input distinct-delay predictor | 2025 | Rescaled control histories + delay difference in; DeepONet vs FNO | Sim | FT+C | N |
| C21 | Delay-adaptive predictor | 2025 | Input history on the delay line + delay estimate | Sim | FT+C | N |
| C22 | Neural stochastic Volterra equations (DeepONet baseline) | 2024/2025 | DeepONet tested on Volterra-type memory dynamics | Sim | FT+C | Y |
| C23 | DeepONet for reliability of stochastic (Bouc-Wen) systems | 2022 | Full forcing history in an MLP branch | Sim | FT | Y |
| C24 | Causality-aware PI-DeepONet for generators | 2026 | Voltage trajectory -> current trajectory (causality mechanism not described) | Sim | Abs | Y (workshop) |
| C25 | Vibration analysis with DeepONet (EWSHM) | 2024 | Loading history -> response, vanilla DeepONet | Sim | Abs | Y (conf.) |
| C26 | PI operator learning with time-dependent forcing (Kandias, MSc thesis) | 2024 | Forcing at 100 sensors in branch, time trunk | Sim | FT (partial) | N (MSc thesis) |
| C27 | FiLM-conditioned DeepONet for composite cure | 2025 | Process-history profile in a FiLM-modulated branch, last-layer transfer to experiments | Sim + Real (validation) | FT | N |
| C28 | Approximate dynamic optimization via DeepONets | 2026 | Target trajectory in branch, Fourier time trunk | Sim | FT | Y (conf.) |
| H1 | Common Task Framework (lag-k DeepONet) | 2025 | Lag window in branch, rollout | Sim | FT+C | Y |
| H2 | Seismic Wavefield CTF | 2025 | Lag window in branch | Sim + Real | FT (partial) | ? |
| H3 | Traffic speed DeepONet (Yu et al.) | 2025 | 12 lags in branch, covariates in trunk | Sim + Real | FT | Y |
| H4 | DeepVIVONet | 2025 | Look-back stack in branch | Real | FT | ? |
| H5 | Time-dependent geometric DeepONet (Rabeh et al.) | 2026 | Channel-stacked frames, CNN branch | Sim | FT+C | Y |
| H6 | DeepGraphONet | 2022/2023 | GNN branch over memory window | Sim + Real | FT+C | ? (conflict) |
| H7 | Floating offshore structures ("DeepONet with history") | 2023/2024 | Past responses in trunk | Sim | FT+C | ? (conflict) |
| H8 | Solar-thermal forecasting DeepONet | 2021 | Output history replaces time in trunk | Sim (real driver) | Abs | Y |
| H9 | Hybrid-DeepONet (steam turbine rotor) | 2026 | LSTM trunk, time masking | Sim | Abs | Y |
| H10 | PIDeepONet-RNN (AM distortion) | 2025 | ConvLSTM encoders in both branch (distortion history) and trunk (temperature history), Hadamard fusion | Sim | FT | N |
| H11 | C-PIDDONet / PIDDONet | 2026 | 1024-sample history in CNN / MLP branches, time trunk queried at future steps, dual DeepONets, online continual adaptation | Sim | FT | Y (conf., venue inferred) |
| M1 | MIONet | 2022 | Multiple branches, tensor product | Sim | Abs | Y |
| M2 | Fourier-MIONet | 2024 | MIONet + Fourier decoder | Sim | Abs | Y |
| M3 | Temporal Neural Operator (TNO) | 2025 | Temporal branch, U-Nets, bundling | Real + Sim | FT | Y (D4: n/f) |
| M4 | TNO precursors and follow-ups (3 papers) | 2024-2026 | U-DeepONet, temporal bundling | Sim | Abs | Y |
| M5 | Single vs. Multiple Branches | 2025 | One vs two GRU branches | Sim | FT+C | N |
| M6 | Physics-informed multiple-input operators (structures) | 2025 | Second (time) trunk vs GRU branch | Sim | FT | N |
| M7 | Pi-DON | 2025 | Common + building branches, future forcings | Sim | FT | Y |
| M8 | D2NO | 2024 | Per-class branches, shared trunk | Sim | Abs | Y |
| M9 | Fed-DeepONet | 2022 | Federated training | n/f | Abs | Y |
| M10 | Multifidelity DeepONets (2 papers) | 2022-2023 | Baseline as extra input, residual | Sim | Abs | Y / ? |
| M11 | MIMONet | 2026 | Multi-input multi-output; 90-point history flattened into an MLP branch | Sim + Real + Rean. | FT+C | Y |
| M12 | PI-DeepONet for Li-ion cell dynamics | 2026 | Whole current protocol + parameters in one branch, field-specific trunks; no lookback window | Sim | FT (partial) | Y (conf.) |
| M13 | Diesel-engine gas flow DeepONet | 2023 | 9 branches / 7 trunks, 10-point input windows + initial conditions, window chaining | Real-in (corrected) | FT | Y |
| M14 | Graph-enhanced DeepONet (hydrogen gas flow) | 2025 | Graph-aggregated branch, no measurement history | n/f | FT | N |
| M15 | Nested Fourier-DeepONet | 2024 | Time as trunk coordinate, nesting across resolution (not autoregressive; corrected) | Sim | FT+C | Y |
| M16 | DeepONet cooling-plant control surrogate (IBPSA 2025) | 2025 | Two same-day profile branches, time trunk; MPC imitation | Real plant, MPC-optimised labels | FT | Y (conf.) |
| M17 | Block-structured DeepONets for building energy | 2026 | Multi-DeepONet / multi-head / multi-branch outputs | n/f | Abs | N (desk rejected, ICLR 2027) |
| M18 | PI Deep-o-Nets for district heating (BuildSys poster) | 2024 | n/f | n/f | Snip | Y (poster) |
| M19 | Bidirectional Fourier-enhanced DeepONet (fibres) | 2025 | Second "temporal branch" of 1-D spectral convolutions over a sampled trace | Sim | FT | N |
| V1 | B-LSTM-MIONet | 2023 | LSTM memory branch, masks, Bayesian | Sim + Real | FT+C | N |
| V2 | NCDE-DeepONet | 2025 | Neural CDE branch | Sim | FT | ? (conflict) |
| V3 | VIDON | 2022 | Set/attention branch | Sim | FT | N |
| V4 | SetONet | 2025 | Deep Sets branch | Sim | FT+C | ? |
| V5 | UQ-SONet | 2025 | Set transformer + CVAE | Sim | FT | N |
| V6 | DeepOSets | 2024 | DeepSets before branch | Sim | Abs | ? |
| V7 | VSON | 2026 | Variational set operator | n/f | FT (partial) | Y |
| V8 | RINO / RI-DeepONet | 2025 | Dictionary projection before branch | Sim | Abs | Y |
| V9 | BelNet | 2023 | Sensor locations as input | Sim | Abs | Y |
| V10 | Discretization-invariant extension | 2023 | Generalised BelNet | Sim | Abs | ? |
| V11 | ON-Traffic | 2025 | VIDON-style set-attention branch over time-stamped probes, receding horizon, NLL uncertainty | Sim | FT+C | N |
| V12 | "RLNO" (ICLR 2025 submission 103) | 2024/2025 | OPERATOR-RNN encoder over sparse irregular observations, latent DeepONet | Sim | Reviews only | ? (ICLR 2025 submission, decision not found) |
| V13 | BLISSNet | 2026 | Transformer branch over a sensor set, SIREN trunk; snapshot-based | Sim | FT | N |
| T1 | Long-time integration with PI-DeepONets | 2023 | Recursive short-interval propagator | none / Sim | FT+C | Y |
| T2 | Local solution operator (Lin, Moya, Zhang) | 2023 | Recursive local operator, RK-2 wrapper | Sim | FT | Y |
| T3 | Synchronous generator DeepONet | 2023 | Local operator, residual, DAgger | Sim | FT | ? |
| T4 | DeepPropNet | 2022/2025 | Recursive causal propagator | Sim | FT | ? (conflict) |
| T5 | Transfer-learning DeepONet | 2022 | Per-step last-layer refit | Sim | FT+C | ? |
| T6 | Hard-constraint PI-DeepONets | 2023 | Exact initial condition, time-stepping | none | FT+C | ? |
| T7 | Phase-Field DeepONet | 2023 | Label-free time stepper | Sim | FT | ? |
| T8 | GraphDeepONet | 2024/2025 | GNN branch, latent rollout | Sim | FT | Rejected at ICLR 2024; ICLR 2024 workshop poster; JCP 2025 per D6 |
| T9 | React-DeepONet | 2023 | Recursive window, ShiftNet, latent variant | Sim | FT | Y (conf.) |
| T10 | Stiff chemical kinetics DeepONets | 2023 | Propagator re-fed | Sim | FT | ? |
| T11 | Cosmological chemistry emulation | 2025 | Plain DeepONet (state, time step) applied iteratively | Sim | FT | Y |
| T12 | Markov DeepONet (dam-break) | 2026 | State-to-next-state | Sim | Abs | Y |
| T13 | PI-MIONet battery state-space | 2023 | Markov state advance, scalar-current branch (constant current only) | Sim | FT | Y |
| T14 | TI-DeepONet | 2025/2026 | du/dt output + embedded RK4 | Sim | FT+C | Y |
| T15 | PITI-DeepONet | 2026 | Physics-informed tangent + integrator | Sim | FT+C | Y |
| T16 | Seismic wave temporal extrapolation | 2026 | TI-DeepONet + FNO corrector, two time levels | Sim | FT+C | N |
| T17 | ANCHOR | 2025 | Residual-triggered solver correction | Sim | FT+C | N |
| T18 | Differentiable predictive control with TI operators | 2025 | TI-DeepONet (state + control branches) as rollout model | Sim | FT+C | N |
| T19 | DOOL | 2025 | Flux output + external Euler | none | FT+C | N |
| T20 | PMNO | 2025 | Linear-multistep wrapper, k = 5 states | Sim | FT+C | ? |
| T21 | MS-DeepONet (MPC) | 2025 | One-shot N-step, state in trunk | Sim | FT+C | Y |
| T22 | Laser thermal processing MPC | 2026 | MS-DeepONet (+ unread "MSD-H" past-data variant) | Sim | FT+C | N |
| T23 | HorizON | 2026 | Static descriptor in branch, cycle number in trunk; no lookback (corrected) | Real + Sim | FT+C | N |
| T24 | NO-FE time-marching coupling | 2025 | Solver coupling, previous-step branch | Sim | FT | ? |
| T25 | FE-DeepONet interfacing | 2022 | Solver coupling | Sim | Abs | Y |
| T26 | Graph simulators vs neural operators | 2025 | Rollout benchmark | Sim | Abs | ? |
| T27 | Rollout reliability of PDE foundation models | 2026 | Rollout benchmark | Sim | Abs | N |
| T28 | Deep neural operators toward ocean forecasting | 2023 | Latent DeepONet, one-shot | Sim | FT | Y |
| T29 | Gray-Scott autoregressive benchmark | 2025 | One previous frame in branch, spatial trunk, rollout; DeepONet left out of the ten-frame tests | Sim | FT (partial) | Y (conf.) |
| T30 | Nine lower-relevance temporal DeepONet papers (incl. SOFC DeepONet-MPC, read in full) | 2021-2026 | Time as coordinate / surrogate in a loop | Sim | Abs (one FT) | mixed |
| T31 | Local neural operators for equation-free analysis | 2025/2026 | One-step DeepONet / RandONet inside Newton-Krylov and projective integration | Sim | FT+C | Y |
| T32 | Equation-free coarse control via local neural operators | 2025 | Short-time steppers in Krylov methods | Sim | Abs | N |
| T33 | CFDBench (Auto-DeepONet variants) | 2024 | One previous frame in branch, teacher forcing, rollout benchmark | Sim | FT+C | ? |
| T34 | Failure modes of neural operators | 2026 | Rollout-horizon stress test of a DeepONet-style model | Sim | FT+C | Y (per OpenAlex) |
| T35 | FinFET temperature DeepONet | 2026 | Recursive next-step map | Sim | Abs | Y |
| T36 | DONTF (DeepONet-Transformer) | 2026 | Rolling next-step prediction with solver hand-back | Sim | Abs | Y |
| T37 | MLReactingFoam | 2026 | Chemistry sub-step operator with adaptive time step | Sim | Abs | N |
| T38 | Exactly conservative PI-DeepONets | 2024 | Projection onto invariants | none | Abs | Y |
| T39 | Multifidelity domain decomposition in time | 2024/2025 | Time-domain decomposition | none | Abs | Y (chapter) |
| T40 | Transfer-learning PI-DeepONet digital twin | 2025 | Long-term prediction from initial conditions, fine-tuning | Sim (unconfirmed) | Abs | Y |
| T41 | Some Best Practices in Operator Learning | 2024 | One-shot DeepONet hyperparameter study | Sim | FT+C | ? |
| T42 | DeepONet for coherent Ising machine dynamics | 2023 | Initial condition -> trajectory | Sim | Abs | Y (workshop) |
| T43 | R_L_Line_Surrogate (code) | n/f | Voltage window + initial current in branch, chained window by window | Sim | README | N (code only) |
| T44 | DeepFingers | 2026 | FNO-layer branch on the current frame, (parameter, next-time) trunk, one-step rollout | Sim | FT | N |
| T45 | First-star chemistry emulator | 2025/2026 | Step-size trunk + timescale-based rescaled update for stable iteration | Sim | FT | Y |
| T46 | Riccati solution operator for time-varying LQR | 2026 | Expansion coefficients of time-varying matrices in branch, time trunk | Sim | FT | N |
| T47 | Cyclic adsorption DeepONet | 2026 | Initial profile -> space-time field; chaining motivated, not evaluated | Sim | FT | N |
| T48 | PI-DeepONet vs sequential PINNs for multi-track LPBF | 2025 | Laser path as time-indexed branch input | none / Sim | FT | N |
| T49 | Laplace neural operator for stiff kinetics (DeepONet baseline) | 2026 | DeepONet step integrator as baseline | Sim | FT | N |
| T50 | Crack-path DeepONets | 2025 | Time in trunk; errors at abrupt events | Sim | FT | N |
| T51 | MIONet closure for parametrized ROMs | 2025 | Closure called at every step of a classical integrator | Sim | FT | N |
| L1 | Microstructure evolution (autoencoder + DeepONet) | 2022 | 80 latent frames in branch | Sim | FT | ? (conflict) |
| L2 | L-DeepONet | 2023/2024 | Latent DeepONet, time in trunk | Sim | FT+C | ? (conflict) |
| L3 | MITONet | 2026 | Latent MIONet, bundled rollout | Sim | FT | Y |
| L4 | NODE-ONet | 2025 | Latent neural ODE + spatial basis | Sim | FT+C | ? (conflict) |
| L5 | PI-Latent-NO | 2025 | Coupled latent DeepONets, time in trunk | Sim | FT+C (pending release) | ? |
| L7 | Nuclear thermal propulsion latent DeepONet | 2026 | Latent iterative prediction | Sim | Abs + PDF fragments | Y |
| L8 | RHYME-XT | 2026 | LSTM flow map for coefficients of a learned spatial basis | Sim | FT+C | N |
| L9 | MF-TTOI-DeepONet | 2025 | Tensor-train cores + operator inference on the temporal core | Sim | FT | N |
| L10 | TDMD-DeepONet | 2025 | Tensor-train cores + DMD on the temporal core | n/f | Abs | Y |
| L11 | Multi-scale L-DeepONet (steam generator) | 2026 | Latent DeepONet, multi-scale time trunk, one-shot | Sim | FT | N |
| L12 | MultiOKAN | 2026 | KAN autoencoder + latent operator, time as input | Sim | Abs | Y |
| L13 | F-OAE (operator autoencoder) | 2026 | DeepONet as autoencoder | Sim | Abs | N |
| L14 | PILE-DeepONet (thermal runaway prognosis) | 2025 | Latent features over time segments of the prior surface-temperature response; 900 s ahead | Sim + one real test experiment | FT | Y (conf.) |
| P1 | Neural operator + RNN for long-time integration | 2023/2024 | RNN after DeepONet | Sim | FT | Y (D8) |
| P2 | DON-LSTM | 2023/2025 | LSTM after DeepONet, multi-resolution | Sim | FT+C | Rejected at ICLR 2024; Neurocomputing 2025 per D6 (unconfirmed) |
| P3 | Bubble growth DeepONet + LSTM | 2024 | Separate noise-driven LSTM for fluctuations | Sim | FT | N |
| P4 | DeepOMamba | 2025 | DeepONet + Mamba time model | n/f | Abs | Y |
| P5 | DeepOJamba | 2026 | Mamba + attention, no trunk | Sim | FT | N |
| P6 | Pseudo-DeepONet | 2026 | Latent recurrent state-space (LinOSS) rollout between encoder and decoder | Sim + Rean. (ERA5) | Abs | N (withdrawn, ICLR 2027) |
| U1 | DeepONet-Grid-UQ | 2022/2023 | Bayesian and probabilistic heads | Sim | FT | Y (D8) |
| U2 | B-DeepONet | 2021/2023 | Replica-exchange SGLD | Sim | Abs | ? (conflict) |
| U3 | UQDeepONet | 2022 | Randomized-prior ensembles | n/f | Abs | Y |
| U4 | Conformalized-DeepONet | 2024 | Split conformal, quantile heads | Sim | Abs | Y |
| U5 | Conformalized virtual sensing (S-DeepONet + MC dropout) | 2025 | GRU branch + conformal | Real-in + Sim | FT | N |
| U6 | Reliable extrapolation of deep neural operators | 2023 | Fine-tuning with sparse observations | Sim | Abs | Y |
| U7 | Active operator learning with predictive UQ | 2025 | Mean and log-std heads in one DeepONet | Sim | FT | Y |
| U8 | DeepONet UQ with stochastic loads | 2023 | Whole load trajectory in an MLP branch, dropout variance; no lookback window | Sim | FT | Y (conf.) |
| F1 | DeepONet-STEC | 2024 | Kernel-built branch, calendar-time trunk | Real + Sim | FT | Y |
| F2 | Ionospheric follow-ups (4 papers) | 2024-2026 | DeepONet-STEC extensions (kernel-built or previous-day branch, future-time trunk) | Real | FT (2 of 4 papers); Abs (2) | Y |
| F3 | DeepONet-P / DeepONet-F streamflow | 2024 | Lookback branch, lead-time trunk, MC dropout | Real + Sim | FT | Y |
| F4 | Dengue DeepONet-GNN | 2026 | 1D-CNN branch over an 8-week window; trunk with GAT region embedding, horizon, season, population; cross-attention fusion; Negative Binomial head | Real | FT | Y (conf.) |
| F5 | DON-WP | 2025 | History branch, future-time trunk | Real | Abs | Y |
| F6 | DeepONet vs LSTM for ship motion | 2024/2025 | Plain DeepONet, 80 wave samples in branch, 20 motion points in trunk | Real | FT (preprint) | Y |
| F7 | Hinged-raft wave energy converter | 2023 | Two branches (wave window, initial state), time trunk, one-shot | Real | FT | Y |
| F8 | Multi-fidelity DeepONet for tunnel settlement | 2024 | Multi-fidelity residual; reversed, zero-padded 64-slot history (causality) | Sim (synthetic "monitoring" data; corrected) | FT | Y |
| F9 | STeP-Diff | 2025 | DeepONet spatial conditioner (mask in trunk) + diffusion forecaster | Real | FT+C | N |
| F10 | GenONet | 2026 | 3D-CNN U-Net branch over 15 radar frames, lead-time trunk, GAN | Real | FT | N |
| F11 | Neural operators for traffic state estimation | 2024 | Standard and POD-DeepONet | Real + Sim | FT+C | Y |
| F12 | PI operator learning for hemodynamics | 2025 | PI-DeepONet as distillation teacher | Real | FT | Y (to appear) |
| F13 | PI-DeepONet for battery SOH | 2026 | Single-cycle feature vector in branch, cycle index in trunk; no lookback window | Real | FT (partial) | Y |
| F14 | Battery internal temperature PC-DeepONet | 2025 | GRU in both branch (7-sample window of 4 signals) and trunk (time stamps), physics loss; current-time estimation | Real | FT | Y |
| F15 | DPSON (air quality, Delhi) | 2025 | Spatial operator per timestamp | Real | Abs | N |
| F16 | Flight-delay DeepONet | 2024 | Tabular DeepONet, no sequence input | Real | FT (partial) | Y |
| F17 | DeepONet surrogate for hydrological model | 2026 | Parameters in branch | Sim | Abs | Y |
| F18 | Wind-farm active power margin | 2026 | 24-step history branch, current-state trunk, Hadamard fusion, mixture of experts + LoRA; nowcast | Sim (apparently synthetic) | FT | Y (conf.) |
| F19 | Redox flow battery forecasting | 2024 | DeepONet vs PatchTST / Autoformer | Sim | Abs | N |
| F20 | COVID-19 forecast comparison | 2023 | Plain DeepONet, 120-day window in branch, time trunk; vs LSTM, PINN | Real | FT | Y |
| F21 | Four DeepONet-vs-sequence-model comparisons (incl. neuronal-dynamics benchmark, read in full with a code link) | 2026 | Benchmarks | Sim | Abs (one FT+C) | mixed |
| F22 | Hodgkin-Huxley operator learning | 2024 | Feed-forward branch on a 3-value pulse encoding; no recurrent branch (resolved) | Sim | FT | Y |
| F23 | Water-quality trustworthiness benchmark (DeepONet vs LSTM vs Informer) | 2025 | MLP branch on forcings + attributes (window ambiguous), lat-lon trunk | Real | FT+C | Y (per OpenAlex) |
| F24 | HDGT compressor DeepONet | 2024 | Physics-structured DeepONet vs LSTM | Real | Abs | Y (conf.) |
| F25 | PI-DADON (rotating machinery virtual sensing) | 2025 | Domain-adversarial PI-DeepONet | Sim + Real | Abs | Y (conf.) |
| F26 | Parameter-embedded neural operators for Li-ion simulation | 2025 | DeepONet baseline with the current profile in the branch; fails on dynamic loads | Sim | FT | Y |
| F27 | DOPLAX (battery SOH) | 2026 | DeepONet-backboned PINN | Real | Abs | N |
| F28 | TimeOperator | 2026 | Patched Transformer branch, context-adaptive multi-basis trunk queried at arbitrary times | Real (GIFT-Eval) + synthetic pre-training | Abs + reviews | Y |
| F29 | PI-DeepONet for Argo ocean temperature | 2026 | DeepONet / PI-DeepONet vs FNO, LSTM | Real | Abs | Y (workshop) |
| F30 | GAPONet / SimLifter | 2025 | Unstacked DeepONet for sim-to-real discrepancy | Real + Sim | Abs | Y (workshop) |
| F31 | C-DeepONet for 72-h PM2.5 (thesis code) | 2026 | Flattened 24-h window + station embedding + exogenous forecast in branch, Fourier lead-time trunk | Real | Code + data | N (MSc thesis, code only) |
| F32 | DeepONet-Weather-Forecasting (code) | 2024 | 30-day window in branch, target date in trunk | Real | Code | N (code only, no paper) |
| F33 | deeponet-irrigation-gpu (code) | n/f | 24-h window in branch, lead-time trunk, residual to persistence | Real | Code | N (code only, no paper) |
| F34 | AIHydroPoints.jl (code) | n/f | Lagged forcings in MLP / Conv / Transformer branches, station trunk | Rean. + model output | Code (README) | N (code only, no paper) |
| F35 | Three other code-only repositories | n/f | Stock notebooks; protocol-conditioned DeepONet; DeepONet vs latent SDE | Real / Sim | README | N (code only) |
| F36 | Continuous Horizon Forecasting | 2026 | CNN / LSTM / Transformer / S4 encoder as branch, Fourier + learned horizon basis as trunk | Real (M1, M3, M4, Tourism) + Sim | FT | N |
| F37 | STFO (DeepONet as baseline) | 2026 | DeepONet baseline (configuration not documented) on continual traffic and air-quality forecasting | Real | FT+C | N |
| F38 | DeepONet with test-time adaptation for mitral regurgitation | 2026 | Single planar snapshot in branch, (x, t) trunk, fine-tuning on sparse measurements | Sim + Real | FT | N |
| F39 | TCV tokamak equilibrium surrogate | 2026 | 134 instantaneous measurements in branch (no history), deployed in real time | Real | FT+C | Y (conf.) |
| F40 | DeepONet-accelerated Bayesian inversion (resin flow) | 2025 | Material fields in branch; sensor series matched by inversion, not fed in | Sim + Real | FT (partial) | N |
| F41 | LANO (autoregressive MIONet baseline) | 2026 | DeepONet-family baseline on partially observed frames | Rean. (ERA5) + Sim | FT+C | ? |
| F42 | Thermal-hydraulic loop model screening | 2026 | DeepONet screened against LSTM, Transformer, temporal FNO | Real | FT | N |
| F43 | Distillation-column PINN twin (DeepONet baseline) | 2026 | DeepONet as time-series baseline | Sim | FT | N |
| F44 | PINN / DeepONet surrogates of the single particle model | 2026 | DeepONet-based PINN under dynamic currents | Sim | Abs | N |
| F45 | STONet | 2022 | Graph-kernel encoder + neighbour-aggregating branch over 12 past steps, (x, t) trunk, 12-step forecast | Real (solar) + WeatherBench fields + Sim | FT | N (no venue found) |
| S | Five surveys/benchmarks + FAIR comparison (section 12) | 2021-2025 | Taxonomy sources | n/a | mixed | mixed |

## Catalogue of verified in-scope papers, organised by type of modification

How to read the entries. Every entry gives the same fields: link, authors, peer-review status, access level (what the researchers actually read), summary, network, inputs and outputs, task and data, and which search direction surfaced it. "Not found", "inferred", "abstract only", "title only" and "background, not re-verified" are carried over from the notes unchanged. Each paper has one home entry; a paper that belongs to several categories is cross-referenced from the others. Direction labels: D1 recurrent branch, D2 attention/convolution, D3 autoregressive/time-marching, D4 causality/memory, D5 real-data forecasting, D6 input encoding, D7 surveys and snowballing, D8 forward citation chaining, D9 domain gap search. Round three: D10 unrun rollout / latent-dynamics queries and Wang & Perdikaris forward citations, D11 unrun memory-operator and sequence-encoder queries, D12 OpenReview / workshops / GitHub / theses / non-English venues, D13 empty real-data domains and DeepONet-inspired models under other names, D14 full-text upgrades, D15 systematic arXiv sweep 2025-2026 and surveys. Round four: D16 browser pass on open-access papers blocked to automated fetching, on OpenReview PDFs and on Google Scholar; D17 rerun of the failed OpenAlex body-text benchmark queries, with Europe PMC, CORE and web-search fallbacks; D18 IEEE Xplore browser pass on the remaining IEEE entries and leads; D19 systematic IEEE Xplore full-text keyword search. Entries marked "upgraded in round four" were revised after a read in those directions; numbers marked "read from an image" were read from a screenshot of a table image and could contain a misread digit. Entries marked "upgraded in round three" or "corrected in round three" were revised after a full-text read; where round-three notes conflicted with the earlier report, the source that read the full text was preferred. Theses, workshop papers, rejected or withdrawn OpenReview submissions and code-only repositories are included when DeepONet-based, with their status stated in the peer-review field.

### 1. Recurrent and sequence-encoder branch networks (GRU, LSTM, state-space)

See also: A1 (S-NOT, GRU + attention), A7 (BP-DeepONet, conv + BiLSTM), A9 (P-DeepGKAN), V1 (B-LSTM-MIONet), V2 (NCDE-DeepONet), U5 (conformal S-DeepONet), H9 (LSTM in the trunk), F14 (GRU in both branch and trunk), F36 (LSTM, CNN, Transformer and S4 encoders as the branch on the M-series). R23 covers both an LSTM and a Transformer branch.

**R1. Sequential Deep Operator Networks (S-DeepONet) for Predicting Full-field Solutions Under Time-dependent Loads**
- Link: https://arxiv.org/abs/2306.08218 ; DOI 10.1016/j.engappai.2023.107258
- Authors: Junyan He, Shashank Kushwaha, Jaewan Park, Seid Koric, Diab Abueidda, Iwona Jasiuk
- Peer reviewed: yes, Engineering Applications of Artificial Intelligence. Notes conflict on the year: D1 gives vol. 127, art. 107258 "printed as 2024 in citing papers"; D3, D6 and the D8 OpenAlex record give 2023.
- Access: full text + code (https://github.com/Jasiuk-Research-Group/S-DeepONet) in D1; full text in D4; abstract only in D3; abstract + repo page in D6.
- Summary: replaces the feed-forward branch with a GRU or LSTM encoder-decoder so a time-dependent load history is encoded as a sequence; the trunk stays a spatial FNN. Only the end-of-history field is predicted. GRU is the recommended variant. D4 notes no causality is enforced: the whole history is consumed first.
- Network: branch = encoder GRU(256) -> GRU(128, last state) -> RepeatVector -> decoder GRU(128) -> GRU(256) -> time-distributed linear dense giving a 101-long branch vector (hidden dimension = number of time steps); trunk FNN [2,101,101,101,101,101,101]; dot product + bias. Parameters: FNN-DeepONet 111,500; GRU 792,422; LSTM 1,039,206.
- Inputs -> outputs: scalar load history at 101 time steps fed as a sequence to the branch; (x, y) nodal coordinates to the trunk -> full field (temperature or von Mises stress) at the final time only.
- Task/data: surrogate modelling; simulated (Abaqus): 4,000 transient heat-transfer cases, 15,000 dog-bone plasticity cases. Relative L2 error: heat FNN 0.119%, GRU 0.062%, LSTM 0.061%; plasticity FNN 2.995%, GRU 0.847%, LSTM 0.919%. Training time roughly 2.5 times that of the FNN version; the comparison is not parameter-matched.
- Surfaced by: D1 (seed; query "sequential DeepONet S-DeepONet GRU branch He Koric"), D3 (arXiv API), D4 (seed; query "sequential deep operator network S-DeepONet time-dependent loads history-dependent"), D6 (query "DeepONet GRU LSTM branch time history input sequential S-DeepONet"), D7 (noted), D8 (used as a seed, 198 citing works).

**R2. Predictions of Transient Vector Solution Fields with Sequential Deep Operator Network**
- Link: https://arxiv.org/abs/2311.11500 ; https://link.springer.com/article/10.1007/s00707-024-03991-2
- Authors: Junyan He, Shashank Kushwaha, Jaewan Park, Seid Koric, Diab Abueidda, Iwona Jasiuk
- Peer reviewed: yes, Acta Mechanica 2024 (volume/pages not found).
- Access: full text + code (https://github.com/Jasiuk-Research-Group/S-DeepONet-transient-predictions; opened in D4, only seen in listings in D1); search snippet only in D6.
- Summary: extends S-DeepONet from "final state, scalar" to "all time steps, vector field" by changing the branch-trunk merge; the GRU branch carries time and the trunk carries space. D4 notes the encoder sees the entire load curve before any step is decoded.
- Network: 4 GRU layers (2 encode, 2 decode), time-distributed dense giving HD = 32 features for every time step, B[HD x S]; trunk FNN [2,101,101,101,101,101,HD x C]; G[n,s,c] = sum_h B[h,s] T[n,h,c] + beta. About 800k parameters (D4: 800,975).
- Inputs -> outputs: load history (lid velocity or applied displacement) built from six RBF-interpolated control points, fed as a sequence; (x, y) to trunk -> C components at S steps on N nodes (flow: 3 x 25 steps x 4,961 nodes; plasticity: 2 x 40 steps x 4,756 elements).
- Task/data: surrogate modelling; simulated (4,000 finite-difference cavity-flow runs; 4,000 Abaqus runs). Relative L2 8.24% (p), 3.47% (u), 6.72% (v); 5.16% (stress), 21.19% (plastic strain). No vanilla-DeepONet numbers.
- Surfaced by: D1 (same query as R1), D3, D4, D6 (snippet), D8 (seed).

**R3. Advanced Deep Operator Networks to Predict Multiphysics Solution Fields in Materials Processing and Additive Manufacturing**
- Link: https://arxiv.org/abs/2403.14795
- Authors: Shashank Kushwaha, Jaewan Park, Seid Koric, Junyan He, Iwona Jasiuk, Diab Abueidda
- Peer reviewed: not found (preprint, March 2024). D1 notes a ResearchGate-listed steel-solidification paper that may be a separate journal article (unconfirmed).
- Access: full text (D1); abstract only (D4). Code: none public.
- Summary: two formulations: an S-DeepONet for steel continuous casting with two time-dependent inputs, and a ResUNet-based DeepONet for directed energy deposition with variable geometry.
- Network (S-DeepONet part): GRU(256) -> GRU(128, last state) -> RepeatVector(101) -> GRU(128) -> GRU(256) -> time-distributed dense -> 101-vector; FNN trunk on N x 2 coordinates with two output components; dot product + bias; 805,796 parameters.
- Inputs -> outputs: two histories (mould displacement, heat flux) at 101 steps into one GRU branch; (x, y) to trunk -> temperature and von Mises stress at the final time.
- Task/data: surrogate; simulated (5,494 Abaqus runs). Coefficient of Prognosis 0.998 / 0.953; no FNN-DeepONet comparison.
- Surfaced by: D1 (query "S-DeepONet OR sequential DeepONet 2025 2026 application ..."), D4.

**R4. Sequential deep operator neural networks for plastic and thermo-viscoplastic transient material behavior**
- Link: https://doi.org/10.1016/j.ijplas.2026.104689
- Authors (as listed by OpenAlex): Jaewan Park, Kazuma Kobayashi, Qibang Liu, Amar Alem Koric, Diab W. Abueidda, Syed Bahauddin Alam, Seid Koric
- Peer reviewed: yes, International Journal of Plasticity, 2026.
- Access: abstract only.
- Summary: presents and compares recent variants of S-DeepONet (GRU branch) and S-NOT for path-dependent plasticity and rate/temperature-dependent thermo-viscoplasticity, predicting full histories of stress, temperature and plastic strain up to four orders of magnitude faster than nonlinear FEA.
- Network: S-DeepONet and S-NOT variants; which are new is not stated in the abstract.
- Inputs -> outputs: variable transient loading (and thermal) histories -> full time histories of several solution fields.
- Task/data: surrogate; simulated FE (steel solidification in continuous-casting moulds; 2D and 3D plasticity).
- Surfaced by: D8 (citing lists of Lu et al. 2021, S-DeepONet, S-NOT; keywords sequential, transformer), D9 (Q-OA1).

**R5. Bridging Sequential Deep Operator Network and Video Diffusion: Residual Refinement of Spatio-Temporal PDE Solutions**
- Link: https://arxiv.org/abs/2507.06133
- Authors: Jaewan Park, Farid Ahmed, Kazuma Kobayashi, Seid Koric, Syed Bahauddin Alam, Iwona Jasiuk, Diab Abueidda
- Peer reviewed: no journal reference found (preprint, July 2025).
- Access: full text, upgraded in round three by D14 from abstract only. Code: only the organisation page https://github.com/ncsa/ is linked; release promised on acceptance.
- Summary: two-stage surrogate: an S-DeepONet gives a coarse space-time prior from the load history; a conditional video diffusion model learns only the residual.
- Network: branch = 4 GRU units over the time-dependent input giving a latent of length 200; trunk = 6 feed-forward ReLU layers on (x, y, t); sum over 200 products plus bias. Diffusion model = depth-4 3D U-Net with attention and EDM sampler; the input function is injected by FiLM and the S-DeepONet prior is concatenated channel-wise.
- Inputs: lid-velocity history (cavity) or load / displacement history (dog-bone) into the branch (sequence length not stated numerically); (x, y, t) into the trunk.
- Outputs: stream function (64 x 64) or von Mises stress (128 x 128) over time; frame count not stated.
- Task/data: surrogate; simulated (4,800 RANS cavity cases; 9,314 Abaqus dog-bone cases; 80/20). Mean relative L2 (flow / plasticity): S-DeepONet 4.58% / 4.43%; diffusion without prior 8.24% / 123%; prior + full-field target 1.11% / 3.17%; prior + residual target 0.829% / 2.94%.
- Surfaced by: D1 (query "S-DeepONet OR sequential DeepONet 2025 2026 application"); listed as an unread lead in D2; D14 (full-text upgrade).

**R6. Spatiotemporal Reconstruction of Global Radiation from Sparse Sensor Sequences (TRON)** (D4 records the title as "From Proxies to Fields: Spatiotemporal Reconstruction of Global Radiation from Sparse Sensor Sequences")
- Link: https://arxiv.org/abs/2506.12045
- Authors: notes conflict. D6 and D7: Kazuma Kobayashi, Tapas Tripura, Jay Phil Yoo, Samrendra Roy, Diab Abueidda, Seid Koric, Souvik Chakraborty, Syed Bahauddin Alam. D4: Kazuma Kobayashi, Samrendra Roy, Seid Koric, Diab Abueidda, Syed Bahauddin Alam (probably different arXiv versions).
- Peer reviewed: no venue found (preprint, May 2025; later versions to Oct 2026).
- Access: full text + code (https://github.com/kkazuma19/CosmicRays-Operator; data doi:10.5281/zenodo.18406046) in D6/D7; D4 read the full text and recorded code as "on request only".
- Summary: DeepONet with a recurrent branch that maps windows of sparse multi-sensor histories to a global field on the last day of the window (a nowcast, not a multi-step forecast). The authors report honest caveats: a per-point quadratic regression (0.063%) beats the LSTM-branch operator (0.096%) on the dose reference, and the gain over a snapshot-branch DeepONet is confounded by training differences.
- Network: single-branch (S-LSTM/S-GRU): 12 stations concatenated per step (T x 12) -> 4-layer LSTM or GRU, 128 hidden -> final hidden state -> layer norm -> FC -> 128-d. Multi-branch: one encoder per station, the 12 latents fused by element-wise multiplication (MIONet-style). Trunk: two hidden layers x 128 ReLU on (lat, lon). Dot product + scalar bias. S-LSTM 519,169 parameters.
- Inputs -> outputs: T daily mean count rates from 12 neutron monitors (T = 7, 30, 60, 90) -> effective dose rate at 65,341 grid points on the final day.
- Task/data: virtual sensing. Real inputs (NMDB 2001-2023; also GHCN-Daily and MeteoSwiss station temperatures, with real targets for weather); simulated dose targets (EXPACS/PARMA). Error roughly flat across window lengths (0.098-0.112%); numbers conflict slightly between notes for the snapshot-branch baseline (D4: 0.16-0.25%; D7: 0.128-0.193%). Sensor outage with mean imputation raised the median error from 0.096% to 0.32%; the authors say explicit handling of missing channels is still needed.
- Surfaced by: D4 (query on streaming / sliding-window DeepONet), D6 (query "DeepONet sparse missing sensors real measurements reconstruction ..."), D7 (query on spatio-temporal attention/history branch with real data).

**R7. Sensing Without Colocation: Operator-Based Virtual Instrumentation for Domains Beyond Physical Reach (STONe)**
- Link: https://arxiv.org/abs/2510.18041
- Authors: Jay Phil Yoo, Kazuma Kobayashi, Souvik Chakraborty, Syed Bahauddin Alam
- Peer reviewed: no (preprint, Oct 2025; v2 March 2026). Access: full text; code not found.
- Summary: extends S-DeepONet to a history-to-future-sequence operator: 180 days of ground neutron-monitor counts are mapped in one pass to a 180-day forecast of the global dose field. Compares FCN, GRU, LSTM and Transformer branches; GRU is best overall (average relative L2 0.0415, day-180 0.0576); the Transformer is better at days 90 and 150. Deployed on a Jetson Orin Nano.
- Network: branch = GRU, LSTM or 8-head Transformer, three hidden layers, latent 128 (flattened-input FCN as the non-recurrent variant); trunk = FCN 2 x 128 producing a basis tensor of size q x p x K_fut; tensor contraction over q + per-channel bias; 3.1M-6.0M parameters.
- Inputs -> outputs: 180 daily counts x 12 stations into the branch; trunk gets normalised (lat, lon) plus a time index (the paper is internally inconsistent on whether the index is future or historical) -> 180 future daily dose fields, non-autoregressive.
- Task/data: forecasting / virtual sensing; real inputs (NMDB), simulated targets (EXPACS); chronological 45/10/45 split. A ridge-regression baseline failed to converge; with 2 of 12 stations the relative L2 rises to 0.1685.
- Surfaced by: D5 (ionosphere/space-weather query), D7 (same query as R6).

**R8. A Score Filter Enhanced Data Assimilation Framework for Data-Driven Dynamical Systems ("R-DeepONet")**
- Link: https://arxiv.org/abs/2603.14863
- Authors: Jingqiao Tang, Ryan Bausback, Feng Bao, Guannan Zhang, Phuoc-Toan Huynh
- Peer reviewed: no (preprint, March 2026). Access: full text; code not found.
- Summary: learned one-step solvers serve as forecast models inside an Ensemble Score Filter; one of them is a DeepONet whose branch is an LSTM over the last several solution snapshots (the paper equates it with S-DeepONet).
- Network: branch = LSTM, 3 hidden layers of width 64, then FC of width 100; trunk = FC hidden layers (64, 100, 100); inner product of two 100-d vectors.
- Inputs -> outputs: 10-step history of the solution at 100 fixed spatial points fed snapshot by snapshot; trunk gets the spatial coordinate only (time is not a trunk input) -> next snapshot (one step ahead, used autoregressively).
- Task/data: forecasting + data assimilation; simulated KdV with synthetic noisy/partial observations.
- Surfaced by: D1 (query "DeepONet recurrent neural network branch RNN-DeepONet OR GRU-DeepONet OR LSTM-DeepONet"), D4 (query "recurrent DeepONet OR GRU-DeepONet OR LSTM-DeepONet").
- Round-three addition (D12): code located at https://github.com/TonyTangTT/Uncertainty_Reduction (the SON/ folder holds the KdV experiments with the "Recurrent DeepONet (R-DeepONet)", "LSTM branch + fully-connected trunk"). The README gives the venue as Numerical Methods for Partial Differential Equations; journal status not independently confirmed.

**R9. No Free Lunch in Flow Surrogates under Time-Varying Boundary Conditions: A Two-Regime Study (GRU-DON, S4D-DON, Mamba-DON)**
- Link: https://arxiv.org/abs/2607.23667
- Authors: Georg Winkler, Martin Stoll
- Peer reviewed: no (preprint; v2 of 24 Sep 2026 under review at Journal of Computational Science). Access: full text (first 100k characters; layer widths not found); code URL not found.
- Summary: benchmarks eight surrogates for transient flows driven by a time-varying boundary ramp. Three are latent autoregressive DeepONets with a sequence-model branch (GRU, diagonal state-space S4D, Mamba). D1 calls it the only verified DeepONet with a state-space/Mamba branch.
- Network: GRU-DON: GRU reads case parameters and the ramp step by step; a linear layer maps the final hidden state to branch coefficients. S4D-DON / Mamba-DON: time-averaged output of the last layer concatenated with projected parameters forms the coefficients. Trunk (all three) reads the current latent state and its control values; the output is a latent increment, z(t+1) = z(t) + dz(t), in POD (k = 8) or autoencoder (dim 32) space. A non-recurrent "Field DeepONet" (branch reads parameters and ramp, trunk reads a space-time query) is the one-shot baseline.
- Inputs -> outputs: scalar parameters + boundary-ramp series into the branch; latent state into the trunk -> latent increment per step, decoded to the full flow field.
- Task/data: rollout forecasting surrogate; simulated FE (3D CMP slurry film; 2D Karman vortex street). Wake rollout RMSE: Mamba-DON 0.326, S4D-DON 0.340, GRU-DON 0.440, Field DeepONet 0.664; shedding power retained about 0.90 versus 0.004. Film flow: Field DeepONet best (nRMSE 0.235 versus 0.332 / 0.393 / 0.538). Training uses a horizon curriculum (1 to 50 or 100 steps) and a temporal-variance penalty.
- Surfaced by: D1 (query "Mamba branch DeepONet OR deep operator network state space model encoder time series"), D3 (arXiv API).

**R10. ScaleONet: Scalable and control-oriented modeling of building cluster thermal dynamics using deep operator networks - A practical case study for a Belgian district**
- Link: https://doi.org/10.1016/j.egyai.2025.100634 ; open version read: https://lirias.kuleuven.be/retrieve/10042a23-26eb-4811-96e1-a6a8aea490fe
- Authors: Muhammad Hafeez Saeed, Maomao Hu, Hussain Kazmi, Geert Deconinck
- Peer reviewed: yes, Energy and AI 22 (2025) 100634.
- Access: full text (published PDF from KU Leuven Lirias), upgraded in round three by D14 from abstract only. Code: not found.
- Summary: a shared branch-trunk surrogate gives day-ahead indoor-temperature trajectories for up to 30 buildings in one pass. The "LSTM branch" is a nonlinear encoder of the whole flattened input, not a recurrence over time. A stand-alone LSTM is slightly better for single buildings, but its error grows with cluster size.
- Network: branch = LSTM with hidden size 500, applied per building with shared weights, "treating each [input] as a single-step sequence with feature length 3N+1"; the paper states "the LSTM acts as a nonlinear encoder of full input functions rather than as an autoregressive temporal model". Trunk = MLP (Dense 100, ReLU) on a cyclic time encoding [sin, cos] plus absolute time; latent dimension 500; inner product. An "MLP-ScaleONet" (MLP branch) is included as an ablation.
- Inputs: per building, the flattened global signals (outdoor air temperature and solar irradiance, 2N values), the HVAC schedule (N values) and the initial indoor temperature (1 value), N = 50 samples per day (28.8-minute sampling). The HVAC schedule and exogenous inputs "are provided over the prediction horizon": they are known same-day (future) drivers, not a lookback. The trunk receives the 50 forecast timestamps.
- Outputs: indoor air temperature at 50 instants of the day for every building (day-ahead, one shot).
- Task/data: control-oriented forecasting; simulated (one year of Dymola / Modelica simulations of thirty GenkNET dwellings, Genk, Belgium). Baselines: persistence, two-state RC model, single-layer LSTM with the same single-step input, MLP-ScaleONet. Median per-building-per-day RMSE 0.59 C (3 buildings), 0.53 C (10), 0.47 C (30) versus 0.95 C for the LSTM at 30. Inference 3.985 ms per sample for 30 buildings.
- Corrected in round three: the earlier report described an LSTM branch encoding sequences of climate and control signals and used ScaleONet as an example of a sequence encoder with a timestamp trunk. The full text shows the LSTM receives a length-1 sequence (it is effectively a gated dense encoder) and that the inputs are future drivers plus one initial temperature, so ScaleONet is not a history-lookback design.
- Surfaced by: D8 (citing lists of Lu et al. 2021 and Wang & Perdikaris), D9 (Q-OA1); D14 (full-text upgrade via Unpaywall -> KU Leuven Lirias).

**R11. Refined Short-Term Forecasting Atmospheric Temperature Profiles in the Stratosphere Based on Operators Learning of Neural Networks**
- Link: https://doi.org/10.1029/2024EA003509
- Authors: Biao Chen, Zheng Sheng, Fei Cui
- Peer reviewed: yes, Earth and Space Science (AGU/Wiley), 2024. Access: abstract only (full text 403). Code: not found.
- Summary: fuses LSTM or BiLSTM with DeepONet to forecast single-station stratospheric temperature profiles for the next 48 h; the BiLSTM operator is reported best, with stable, low accumulated error; also applied to high-latitude temperature and mid-latitude wind profiles.
- Network: three sub-networks: one approximates the discrete temperature-profile function, one represents pressure-height information, and a "third branch" encodes the time domain. LSTM/BiLSTM exploits the time-series correlation. Which sub-network holds the recurrent layers and how the three are merged could not be confirmed (D9 reads the recurrent layers as sitting in the profile branch; D8 says the placement is unconfirmed; the paper cites MIONet).
- Inputs -> outputs: hourly temperature profiles between 20 and 50 km (history length not found), pressure-height coordinate, time coordinate -> temperature profile over the next 48 h, tested iteratively.
- Task/data: forecasting; ERA5 reanalysis (observation-constrained reanalysis, not raw measurements).
- Surfaced by: D8 (citing lists of Lu et al. 2021 and MIONet; keywords time series, forecast, LSTM, memory), D9 (Q-OA1; forecast, lstm, bilstm).

**R12. Multi-Horizon Stock Forecasting with Deep Operator Neural Networks (DeepONet)**
- Link: https://ieeexplore.ieee.org/document/11400032 ; https://doi.org/10.1109/ocit66168.2025.11400032
- Authors: Asha Devi, Pranati Mishra, Ranjan Kumar Dash, Debadutta Mishra
- Peer reviewed: yes (conference), 2025 OITS International Conference on Information Technology (OCIT), 18-20 Dec 2025, Bhubaneswar; added to Xplore 2 Mar 2026.
- Access: full text (IEEE Xplore HTML), upgraded in round four by D16 from abstract only. Table 2 was read by D18 from a screenshot of the table image (could contain a misread digit); Table 1 (data shapes) not read. Code: not found.
- Summary: a DeepONet with an LSTM branch reads a 30-day price window and a dense trunk represents the 10 future positions; the output is the 10-day-ahead trajectory in one pass. The paper is thin: the methodology section is half a page and the literature review is largely about intrusion detection. Quality is low; cite it as an existence proof, not as evidence of performance.
- Network: "the branch network is simulated using LSTM of size 128 and dense layer with size 64 with ReLu activation function while trunk network is by only dense layer with size 64 and ReLu activation function. The embedding dimension is 128". Combination: standard sum of products, S_hat(t) = sum_k B_k(u) T_k(t).
- Inputs: branch = previous 30 daily prices ("the input window size is 30"); input variables beyond the price are not stated. Trunk = the output-window positions; the wording is unclear about whether the trunk gets time indices only.
- Outputs: 10 future daily values ("the output window has a size of 10"), direct multi-step, single pass. One sentence says the output "is the numerical derivatives over a specified future time", which conflicts with the rest of the paper; unresolved.
- Task/data: forecasting; real data (Yahoo Finance, Apple and Nifty 50, 1 Jan 2023 to 1 Jan 2025; the discussion later says "only five years historical stock price", which conflicts with the stated range). Split 70/30 for Apple and 80/20 for Nifty 50. Baselines: SVR and LSTM. The abstract's claim of robustness to "noise and outliers" has no corresponding experiment in the text read.
- Results (Table 2, RMSE, Apple / Nifty 50, read from an image): SVR 57 / 82; LSTM 5.27 / 13; DeepONet 3.84 / 3.84. Units and normalisation are not stated. **Unreliable comparison**: the DeepONet RMSE is the identical value on two assets whose price levels differ by roughly two orders of magnitude, while the baseline errors differ; the D18 reader judged this implausible unless the DeepONet was scored on a different scale or a value was copied. Do not rely on it.
- Surfaced by: D9 (Q-OA1; stock, financ, time series, forecast, lstm); D16 (browser pass, URL opened https://doi.org/10.1109/ocit66168.2025.11400032); D18 (table re-read); seen again in D18's Xplore search "DeepONet LSTM forecasting" and in D19.

**R13. Graph-Structured Physics-Informed Deep Operator Network for Simulating Hydrodynamics of Tidal River Networks (GS-PI-DeepONet)**
- Link: https://doi.org/10.3390/w18172094
- Authors: Lei Fang, Yuanhao Xiao, Jiao Yuan, Yiyi Ma, Honglin Li
- Peer reviewed: yes, Water (MDPI), 2026. Access: full text; no code.
- Summary: LSTM branch over a sliding window of boundary series combined with a graph-convolution trunk over river nodes; shallow-water residuals in the loss.
- Network: branch = two-layer LSTM (hidden 128) over an 8-step window of two boundary series -> MLP -> coefficients for three channels (h, u, v) x 128 basis functions; trunk = FC -> two GCN layers over a k-nearest-neighbour node graph taking (x, y, bed elevation, t); inner product + bias per variable.
- Inputs -> outputs: 8-step window of upstream discharge and downstream water level; node coordinates and time -> water depth and velocity fields.
- Task/data: surrogate with temporal extrapolation; simulated (Delft3D model of a Pearl River Basin network; Delft3D itself calibrated on a 2021 flood). In-window depth MAE 0.016 m (NSE 0.999); extrapolation to 100-200 min MAE 0.244 m (NSE 0.622).
- Surfaced by: D9 (Q-OA1; flood, river, lstm, memory).

**R14. Hybrid DeepONet-SHRED-ROM Framework for Rapid Prediction of Flow Fields Across Geometry Variations**
- Link: https://doi.org/10.33774/coe-2026-6h7gp-v2
- Authors: Rohan Kunala, Samuel Asefa, Irenov Joel
- Peer reviewed: no (Cambridge Open Engage working paper, 2026). Access: full text in D9, abstract only in D8; code not found.
- Summary: a SHRED-like recurrent encoder over sparse sensor histories feeds a geometry-conditioned DeepONet; includes an explicit ablation against a DeepONet given only current sensor readings.
- Network: two-layer LSTM (hidden 192) over the sensor history; the temporal latent is concatenated with an encoded geometry/flow-parameter vector and passed to the branch; trunk takes Fourier-feature-encoded (x, y); speed-norm consistency loss.
- Inputs -> outputs: 30-step history of 12 fixed sparse velocity sensors + obstacle and flow parameters -> two velocity components and speed at arbitrary points.
- Task/data: flow-field reconstruction; synthetic finite-core vortex-wake dataset. Mean relative L2 0.047 on 20 unseen geometries.
- Surfaced by: D8 (Lu et al. citing list; history, recurrent, temporal), D9 (Q-OA1).

**R15. Cycle-Consistent Framework for Mooring Tension Prediction in Floating Offshore Wind Turbines**
- Link: https://doi.org/10.58286/33731 ; https://www.ndt.net/article/ewshm2026/papers/EWSHM_2026_1260.pdf
- Authors: Kajal Thakur, Nikhil Mahar, Gajendra Yadav, Subhamoy Sen
- Peer reviewed: EWSHM 2026 workshop proceedings (e-Journal of Nondestructive Testing). Access: full text; code not found.
- Summary: DeepONet-inspired forward (motion -> tension) and backward (tension -> motion) models coupled by a progressively weighted cycle-consistency loss, for noisy, sparsely sampled sequences.
- Network: branch = two stacked stateful LSTM layers (128 units) + dense projection (128, ReLU); trunk encodes time.
- Inputs -> outputs: sequences of length 200 with three channels (surge, sway, heave) -> mooring tensions at fairleads.
- Task/data: virtual sensing; simulated (OpenFAST, OC4 semi-submersible, 2 Hz, 0/5/10% Gaussian noise). RMSE 3.54 -> 1.84 kN and R2 0.8755 -> 0.9663 at 0% noise; R2 0.3648 -> 0.9338 at 10% noise versus forward-only.
- Surfaced by: D9 (Q-OA1; wind turbine, structural health, sequence).

**R16. Memory-Encoded Deep-ONet (M-Deep-ONet) for Transient Circuit Behavioral Modeling**
- Link: https://ieeexplore.ieee.org/document/11411731 ; https://doi.org/10.1109/edaps66187.2025.11411731
- Authors: Phoo Pyae Pyae Linn, Ethan Thieme, Xu Chen
- Peer reviewed: yes (conference), 2025 IEEE Electrical Design of Advanced Packaging and Systems (EDAPS), 15-17 Dec 2025, Hokkaido; added to Xplore 3 Mar 2026. Short paper (four sections).
- Access: full text (IEEE Xplore HTML), upgraded in round four by D16 from abstract only. Table III was read by D18 from a screenshot of the table image (could contain a misread digit). Code: not found.
- Summary: DeepONet is extended with (i) a "sequential observer" (GRU or LSTM) that estimates an internal state from the input and past-output sequences and (ii) a "memory encoder" network that encodes the past outputs directly. The model predicts the output at the next time point and is rolled out autoregressively with a sliding window. On a lossy transmission line the abstract reports "up to 97% error reduction on in-distribution data and 58% error reduction on out-of-distribution data compared to DeepONet" ([IEEE Xplore](https://ieeexplore.ieee.org/document/11411731)).
- Network: three sub-networks plus an observer. Observer: x_hat = F(u, y_tilde), F = GRU or LSTM. Branch g takes (u, x_hat, phi), where phi is the circuit-parameter vector; trunk f takes the query time t_M; memory encoder h takes y_tilde (the M-1 previous outputs). The combination is not the dot product: "Unlike the unstacked DeepONet, we use a linear function psi(.) as the final output layer", y_hat(t_M) = psi(g(u, F(u, y_tilde), phi), f(t_M), h(y_tilde)). Sizes: "a 4-layer branch network, a 3-layer trunk network, and a 3-layer memory encoder network"; widths not stated in the text.
- Inputs: u = input voltage/current sampled at M window points; y_tilde = output at the M-1 previous time points; circuit parameters phi = {R1, R2, C} (the plain DeepONet baseline used M = 30 and phi = {R1, R2, C, t_r, t_f}); trunk gets t_M. Variants trained: M-DeepONet-GRU-10 and M-DeepONet-LSTM-10 (M = 10). Data interpolated to a uniform step of about 2 ps (sequence length 10,000), then "subsampled at a predefined rate" (rate not stated) and cut into sliding windows.
- Outputs: y_hat(t_M), one step. Inference is autoregressive: "we assumed the initial memory {y_1,...,y_(M-1)} was known, then iteratively predicted the future output ... the predicted output y_hat(t_M) was appended to the memory array". The time step at inference may differ from training ("adaptive time steps").
- Task/data: circuit behavioural modelling; simulated (Keysight ADS transient simulations of a lossy transmission line with a parallel C and R2 load). D1: 3,125 simulations, 20 ns, 10 ns period; D2: 500 simulations, 30 ns, 6 ns period; D3: 500 simulations, 40 ns, 6 ns period (out-of-distribution). Five swept parameters. Trained on D1 and D2 (AdamW, lr 0.001, 10,000 epochs, loss alpha*L1 + beta*L2).
- Results (Table III, NRMSE on D1 / D2 / D3 and parameter count, read from an image): GRU 21.8% / 17% / 21% / 203,009; LSTM 20.8% / 16.2% / 22.1% / 270,593; DeepONet 15.5% / 18.5% / 36% / 68,289; M-DeepONet-GRU-10 0.75% / 0.48% / 14.9% / 112,565; M-DeepONet-LSTM-10 1.03% / 0.37% / 15% / 113,717. The plain DeepONet is slightly better than GRU / LSTM on D1 but the worst model out of distribution; the observer plus memory encoder cuts in-distribution error by a factor of about 20-50 and still leaves about 15% NRMSE out of distribution, better than the pure GRU / LSTM (21-22%) but not small. Inference under 1 ms per step. Authors note "performance limitations on out-of-distribution data and in longer transient simulations" and that "Determining the optimal memory length remains problem-dependent".
- Surfaced by: D8 (sequential, recurrent, memory), D9 (Q-OA1; recurrent, rnn, delay, memory); D16 (browser pass, URL opened https://doi.org/10.1109/edaps66187.2025.11411731); D18 (table re-read).

**R17. Passive-Active Cooperative Control of Wave Energy Converters With Wave Excitation Force Prediction (LED-Net)**
- Link: https://ieeexplore.ieee.org/document/11804723 ; https://doi.org/10.1109/tste.2026.3755235
- Authors: Qi Zhang, Haicheng Zhang, Pengcheng Li, Daolin Xu
- Peer reviewed: yes, IEEE Transactions on Sustainable Energy, Early Access, published 19 Nov 2026, pages 1-12. Access: abstract only. Re-tried in round four by D16 and D18: the Xplore page has no HTML body for this early-access article (PDF only; not downloaded). Code: not found.
- Summary: "A long short-term memory-enhanced DeepONet (LED-Net) provides the future wave excitation force required for rolling optimization" inside a nonlinear MPC loop for a wave energy converter with an adaptive bistable mechanism. "LED-Net retains the main trend and phase variation of the future wave excitation force."
- Network: placement of the LSTM not stated in the abstract. Architecture, lookback and horizon: not found. D18 calls it the most relevant unread IEEE item.
- Inputs -> outputs: past excitation force / wave history (not stated) -> future excitation-force trajectory over the MPC horizon.
- Task/data: forecasting for control; numerical (simulated) study. Maximum increase in mean captured power 81.83%, maximum reduction in PTO-force RMS 47.58%; "Under the Strong error condition, the maximum reduction in mean captured power is 4.53%".
- Surfaced by: D9 (Q-OA1; memory); D16 and D18 (browser retries, URL opened https://doi.org/10.1109/tste.2026.3755235).

**R18. Neural Operators and Deep Learning for Classification of Faults in Oil Wells (S-DeepONet on the 3W dataset)**
- Link: https://doi.org/10.29327/1989232.26-247
- Authors: Luiza Helena de Andrade (only author indexed)
- Peer reviewed: conference paper (Brazilian automation society OJS, 2026); review status not verified. Access: abstract only.
- Summary: applies S-DeepONet to multiclass classification of undesirable events from raw multivariate sensor windows, against LSTM, GRU, 1D CNN and recurrent autoencoders. 1D CNN and GRU reach weighted F1 up to 97.6%; S-DeepONet reaches mean balanced accuracy 0.917, so it does not beat the plain sequence models.
- Network: S-DeepONet as published; adaptations for classification not found.
- Inputs -> outputs: overlapping temporal windows of five sensor variables (after missing-data handling and frozen-sensor detection) -> event class.
- Task/data: fault classification; real data (public 3W dataset, about 21 wells over four years).
- Surfaced by: D8 (citing lists of Lu et al. and S-DeepONet), D9 (Q-OA1; lstm, recurrent, missing data).

**R19. DeepONet-LSTM Neural Operator for Output Feedback Control of Reaction Diffusion PDEs** (recurrent module next to, not inside, the branch)
- Link: https://arxiv.org/abs/2608.24699
- Authors: Jing Zhang, Jie Qi, Linglong Jiang
- Peer reviewed: no (preprint, Aug 2026). Access: full text + code (https://github.com/JingZhang-JZ/deeponet-lstm-rd-output-feedback) in D1; abstract only in D3 and D7.
- Summary: a causal output-feedback boundary controller. A DeepONet encodes the time-invariant reaction coefficient once; an LSTM then consumes the boundary measurement history step by step, conditioned on that encoding. Includes an approximation theorem and a closed-loop practical-stability proof. A plain DeepONet without history "did not reliably stabilize the loop" (no numbers).
- Network: DeepONet (branch: coefficient at N_x sensors; trunk: spatial coordinates) -> embedding z; per step the LSTM input is [z, p_j]; an output network maps the hidden state to the scalar control. About 2.38e5 parameters.
- Inputs -> outputs: coefficient samples (once) + normalised measured boundary flux, one sample per step -> scalar boundary control per step.
- Task/data: control; simulated (10,000 closed-loop backstepping trajectories).
- Surfaced by: D1 (query "DeepONet LSTM branch network time series history operator learning"), D3 (arXiv API), D7 (query on DON-LSTM / DeepONet-LSTM names).

**R20. ThermoDT project page (not a paper; anecdotal, unreviewed)**
- Link: https://nuralik.github.io/Beyond-the-Thermostat-Advancing-Building-Automation-with-Thermal-Digital-Twins/progress.html
- Authors: not named. Peer reviewed: no (project page). Access: page read.
- Summary / network: DeepONet with a 2-layer LSTM branch (128 units) over a 48-step window of 5-minute data from real wireless sensors (the notes give 12 sensors in one place and 13 nodes over 40 days in another); trunk on (x, y). The page reports mean R2 0.9310 for the LSTM branch versus 0.9301 for a snapshot branch and calls the gain negligible.
- Task/data: building thermal field; real sensor data.
- Surfaced by: D4.

**R21. traffic-surrogate-rl (GRU-branch DeepONet plant model; code only)**
- Link: https://github.com/LejunZhou/traffic-surrogate-rl
- Authors: GitHub user LejunZhou. Peer reviewed: not found (the README refers to a "paper study (ACC 2027)"; no paper found). Access: README only.
- Summary: a DeepONet ensemble serves as the plant model for training a PPO ramp-metering controller, with SUMO used sparingly as ground truth.
- Network: "Branch input (2, K) = [d/2500, q_r/1600]; a 2-layer GRU read-out (the dilated causal conv of the draft is 20× slower on CPU and kept as the ablation); trunk 3 × 512 split into density and flow halves; band-weighted MSE + exit-flow MSE; 5 bootstrap members." The dilated causal convolution branch kept as an ablation is the only WaveNet-style branch mentioned anywhere in the notes, and it exists only in an unpublished repository.
- Inputs -> outputs: histories of the two boundary inflows as a 2-channel sequence into the GRU branch; trunk input not specified in the README section read -> density trajectories and exit flow.
- Task/data: simulated (SUMO).
- Surfaced by: D12 (GitHub API query deeponet+gru and README search).

**R22. Adversarial Vulnerabilities in Neural Operator Digital Twins: Gradient-Free Attacks on Nuclear Thermal-Hydraulic Surrogates**
- Link: https://arxiv.org/abs/2603.22525
- Authors: Samrendra Roy, Kazuma Kobayashi, Souvik Chakraborty, Rizwan-uddin, Syed Bahauddin Alam
- Peer reviewed: no (preprint, March 2026). Access: full text (first 100k of 198k characters); no code.
- Summary: sparse, physically plausible input perturbations found by differential evolution raise relative L2 error from about 1.5% to 37-63% in four operator models (MIMONet, NOMAD, S-DeepONet, POD-DeepONet). Negative result for the GRU-branch S-DeepONet: it is the most exploitable (maximum error 62.8% and 94.5% attack success at three perturbed points, versus 25.2% success for POD-DeepONet); all successful single-point attacks pass z-score anomaly detection.
- Network: S-DeepONet with a GRU encoder in the branch (1.8M parameters), sum of branch-trunk products.
- Inputs -> outputs: branch 1 = two scalars; branch 2 = 100-point axial wall heat-flux profile, which the GRU reads as a sequence along the spatial axis (not a time history); trunk = 3,977 spatial coordinates -> pressure and velocity components.
- Task/data: field reconstruction; simulated (1,546 CFD cases).
- Surfaced by: D15 (arXiv API all:deeponet).

**R23. Surrogate Modeling of Refrigerant Circuits Using Machine Learning (DeepOTransformer / DeepOLSTM)** (new in round four)
- Link: https://ieeexplore.ieee.org/document/11227965 (DOI 10.1109/IJCNN64981.2025.11227965)
- Authors: Naoto Naka, Bisser Raytchev, Takumi Uemura, Mikimasa Kawaguchi, Kenta Kobayashi, Yoshiharu Ueki (acknowledgement: supported in part by Mazda Motor Corporation and JSPS KAKENHI)
- Peer reviewed: yes (conference), 2025 International Joint Conference on Neural Networks (IJCNN), 30 June - 5 July 2025, Rome; added to Xplore 14 Nov 2025.
- Access: full text (IEEE Xplore HTML, all sections). Tables I-IV read from screenshots of the table images (could contain misread digits). Code: not found.
- Summary: two history-input DeepONet variants for a multivariate dynamical system with control inputs. The branch encodes a 10-second window of all past signals with a Transformer encoder (DeepOTransformer) or LSTM layers (DeepOLSTM); the trunk does not take a time coordinate but the control signals for the next step; the two are fused by element-wise multiplication. The model predicts 1 second ahead and is used recursively. On two CAE-simulated datasets both variants beat a plain Transformer, a plain LSTM and a standard DeepONet on most variables ([IEEE Xplore](https://ieeexplore.ieee.org/document/11227965)).
- Network: branch (DeepOTransformer) = embedding to d_model + positional encoding + Transformer encoder + linear projection; branch (DeepOLSTM) = LSTM layers + linear layer with ReLU; branch output shape (out_len, num_pred, width). Trunk (shared) = several linear layers with ReLU on the future control signals, projected to the same shape. Fusion: "element-wise multiplication along the width dimension to produce the final predictions". Layer counts, d_model, number of heads, LSTM size and width: not found. The authors state their motivation: "we identified a key limitation in the standard approach of using temporal coordinates as trunk network inputs. Our preliminary experiments revealed that these coordinates provided insufficient feature representation for accurate prediction."
- Inputs: branch = all features over the previous 10 seconds (50 features for DS-T1200D50, 62 for DS-T3300D62; 1-second steps implied); trunk = control signals for the next 1 second (9 or 15 control channels).
- Outputs: the non-control features (41 or 47) for the next 1 second; "These predictions can then be used recursively for generating longer-term forecasts". Evaluation is over whole sequences of 1,200 s and 3,300 s; the text does not state explicitly that the reported errors are from closed-loop rollout.
- Task/data: surrogate / multi-step prediction; simulated only (1D-CAE model of a dual-purpose electric-vehicle refrigerant circuit). Number of sequences and train/test split: not found.
- Results, ADE in kW (Table II, read from an image; air-cooled condenser / chiller / compressor / evaporator / water-cooled condenser). DS-T1200D50: BaseTransformer 0.217 / 0.147 / 0.079 / 0.138; LSTM 0.151 / 0.123 / 0.047 / 0.070; DeepONet 0.144 / 0.066 / 0.040 / 0.074; DeepOTransformer 0.054 / 0.025 / 0.019 / 0.032; DeepOLSTM 0.072 / 0.029 / 0.022 / 0.045. DS-T3300D62: BaseTransformer 0.359 / 0.073 / 0.247 / 0.389 / 0.739; LSTM 0.253 / 0.127 / 0.229 / 0.418 / 0.730; DeepONet 0.140 / 0.036 / 0.110 / 0.122 / 0.303; DeepOTransformer 0.123 / 0.029 / 0.111 / 0.103 / 0.245; DeepOLSTM 0.125 / 0.025 / 0.079 / 0.082 / 0.215. FDE (Table III) shows the same ordering. Prediction time (Table IV, seconds, the two datasets): CAE 2,400-3,600 / 6,600-9,900; DeepONet 0.468 / 2.079; DeepOLSTM 0.588 / 3.494; LSTM 0.697 / 2.388; BaseTransformer 0.804 / 3.992; DeepOTransformer 2.296 / 7.701.
- Caveats (D18 reader): the configuration of the "DeepONet" baseline (what its branch and trunk receive) is not described, so it is unclear whether the gain over it comes from the sequence encoder, from putting controls in the trunk, or both; there is no ablation separating the two. Hyperparameters, number of training trajectories and seeds are not given. Even the plain DeepONet beats both the plain LSTM and the plain Transformer on almost every variable.
- Relation to other entries: the trunk-takes-future-controls design is the mirror image of the SOFC DeepONet-MPC paper in T30 (controls in branch, state in trunk) and close to the MPC-oriented entries C2 and T21.
- Surfaced by: D18 (IEEE Xplore search https://ieeexplore.ieee.org/search/searchresult.jsp?queryText=DeepONet LSTM forecasting ; URL opened https://ieeexplore.ieee.org/document/11227965/). The title contains neither "DeepONet" nor "operator". Seen again in D19.

### 2. Attention, transformer and convolutional encoders, and changes to the branch-trunk fusion

See also: R7 (STONe, Transformer branch variant), H1-H2 and H5 (channel-stacked CNN branches), M3 (TNO, U-Net branches), V3-V6 (set/attention branches), R23 (DeepOTransformer, Transformer-encoder branch over a 10-s window), F4 (1D-CNN branch with cross-attention fusion), F45 (STONet, graph-kernel encoder before the branch).

**A1. Sequential Neural Operator Transformer for High-Fidelity Surrogates of Time-Dependent Non-linear Partial Differential Equations (S-NOT)**
- Link: https://arxiv.org/abs/2507.03272 ; journal listing https://www.sciencedirect.com/science/article/pii/S0952197626007098
- Authors: Qibang Liu, Seid Koric
- Peer reviewed: notes conflict. D3, D4 and D7 record it as a preprint (July 2025); D1 and D2 found a ScienceDirect listing and inferred Engineering Applications of Artificial Intelligence 2026 from the PII; D8's OpenAlex record confirms Engineering Applications of Artificial Intelligence 2026. Volume/pages not found.
- Access: full text + code (https://github.com/QibangLiu/SNOT) in D1, D2, D4, D7; abstract only in D3.
- Summary: successor to S-DeepONet. Keeps the GRU stack for the load history, adds self-attention on top, and replaces the dot-product merge with cross-attention between encoder outputs and query-point embeddings.
- Network: stacked GRUs -> sinusoidal positional encodings -> self-attention blocks with residuals and layer norm; output is KEY/VALUE. Query points -> NeRF-style positional encoding + MLP (QUERY) -> cross-attention blocks -> MLP head. No inner product. Heads/blocks not stated; about 0.8-1.1M parameters.
- Inputs -> outputs: loading histories (heat flux + displacement; pressure; displacement) as per-step sequences; spatial query points -> end-state fields (temperature, stress, equivalent plastic strain).
- Task/data: surrogate; simulated FE (steel solidification 5,000 samples, with boundary profiles "based on plant measurements"; 3D lug 10,000; dog-bone, where D2 says 4,000 used and D7 says 15,000). Stress relative L2 versus S-DeepONet: 18.1% -> 4.3%, 11.6% -> 5.31%, 2.01% -> 1.13%. Vanilla DeepONet not benchmarked.
- Surfaced by: D1 (first S-DeepONet query), D2 (query "DeepONet transformer branch network time series"), D3 (arXiv API), D4, D7 (query "DeepONet transformer branch history-dependent sequence operator learning 2024 2025"; snowball from the Zhong et al. benchmark), D8 (seed).

**A2. An Enhanced DeepONet Framework Integrating Transformer and Causal Convolution for Gas Turbine Performance Prediction**
- Link: https://link.springer.com/chapter/10.1007/978-3-032-00968-5_95
- Authors: Yiyang Liu, Xiaomo Jiang (Dalian University of Technology) (found in round four by D16; earlier rounds could not retrieve them).
- Peer reviewed: yes (conference proceedings chapter), Proceedings of the UNIfied Conference of DAMAS, IncoME and TEPEN Conferences (UNIfied 2025), Mechanisms and Machine Science vol. 188, Springer; published 2 January 2026.
- Access: abstract only ("This is a preview of subscription content"); D16 read the abstract, keywords and a 10-item reference list on the landing page. Code: not found.
- Summary: predicts gas-turbine efficiency, heat rate and power output. "The method replaces the conventional trunk network of DeepONet with Transformer ... capable of dynamically capturing complex temporal dependencies and long-range dependencies in historical data relevant to the prediction target through its self-attention mechanism. Additionally, causal convolutional units are embedded into the branch network to ensure temporal causality." Lower MSE and MAE than "traditional DeepONet models" (no numbers).
- Network: trunk = Transformer encoder; branch = network with causal convolution units; fusion and sizes not found.
- Inputs -> outputs: historical operational data (tokenisation not found) -> efficiency, heat rate, power output. Inference, flagged as inference by D16: the phrase "historical data relevant to the prediction target", together with the reference list citing Osorio et al. (H8), suggests the Transformer trunk receives the target's own history and not a time coordinate; this is not confirmed by text that could be read.
- Task/data: performance prediction; "validated using real-world gas turbine operational data".
- Surfaced by: D2 (query on transformer DeepONet hybrid forecasting measured data); D16 (browser pass, URL opened https://link.springer.com/chapter/10.1007/978-3-032-00968-5_95).

**A3. DeepONet-Inspired Architecture for Efficient Financial Time Series Prediction (CLT)**
- Link: https://www.mdpi.com/2227-7390/12/24/3950 (DOI 10.3390/math12243950)
- Authors: Zeeshan Ahmad, Shudi Bao, Meng Chen
- Peer reviewed: yes, Mathematics (MDPI) 12(24):3950, Dec 2024.
- Access: full text (first ~100k characters) in D1, D2, D5, D7; abstract only in D6. No code.
- Summary: a loosely DeepONet-style two-subnet forecaster: transformer encoder + 1D CNN "branch" over features, LSTM "trunk" over timestamps. Outputs are concatenated and passed to an MLP, not multiplied. Beats classical ML and RNN baselines; it is the slowest model compared. No vanilla DeepONet baseline. A ResearchGate rendering of the abstract mentions TABL + TCN, which conflicts with the full text.
- Network: branch = transformer encoder (multi-head self-attention) -> 1D CNN ("STFT-based 1D convolution"); trunk = LSTM; fusion = concatenation + MLP. Six hidden layers reported best. Whether positional encoding is applied in the final model is not confirmed.
- Inputs -> outputs: feature windows of shape (floor(L/p), p, k) into the branch; timestamps scaled to [0,1], shape (floor(L/p), p), into the trunk (p not found) -> residualised 15-minute log return (crypto) or index price.
- Task/data: forecasting; real (G-Research Crypto, Kaggle, 13 assets, minute level; 20 years of daily Yahoo Finance data for 8 indices). Bitcoin R2 0.9734. D5 notes an unexplained scale gap between baseline and ablation tables.
- Surfaced by: D1 (query "LSTM-DeepONet OR DeepONet-LSTM OR LSTM DeepONet prediction"), D2 (TCN query), D5 (queries "DeepONet time series forecasting real data" and "DeepONet stock price volatility financial time series"), D6, D7.

**A4. Conformalized Prediction of Post-Fault Voltage Trajectories Using Pre-trained and Finetuned Attention-Driven Neural Operators (QAF-DeepONet)**
- Link: https://arxiv.org/abs/2410.24162
- Authors: Amirhossein Mollaali, Gabriel Zufferey, Gonzalo Constante-Flores, Christian Moya, Can Li, Guang Lin, Meng Yue
- Peer reviewed: notes conflict. D2 and D6: no journal reference found (preprint, Oct 2024); D3: Neural Networks per Semantic Scholar metadata (unconfirmed).
- Access: full text (D2, D6); abstract only (D3); search snippet (D5). Code not found.
- Summary: Quantile Attention-Fourier DeepONet forecasts the unobserved post-fault voltage trajectory from the observed segment, with federated pre-training, fine-tuning and split conformal calibration. The paper states MLP branches "may not be suitable for processing input functions that contain temporal sequences".
- Network: branch = linear projections -> one self-attention layer over the zero-padded sequence -> MLP; trunk = random Fourier features of query time -> MLP; inner product, with duplicated sub-networks for the 0.025 and 0.975 quantiles; pinball loss. No positional encoding mentioned.
- Inputs -> outputs: observed trajectory (pre-fault, fault-on, short post-fault window; variable length, zero-padded to T_max) -> lower and upper quantile at arbitrary future query times.
- Task/data: probabilistic trajectory forecasting; simulated (New England 39-bus; 6,000 pre-training + 3,000 fine-tuning trajectories). PICP 76.18% / 81.47% before conformalisation. No vanilla DeepONet baseline.
- Surfaced by: D2 (multi-head attention query), D3 (arXiv API, related to U1), D6 (query "transformer DeepONet branch self-attention sequence input ...").

**A5. Data-driven modeling of unsteady flow based on deep operator network**
- Link: https://arxiv.org/abs/2404.06791
- Authors: Heming Bai, Zhicheng Wang, Xuesen Chu, Jian Deng, Xin Bian
- Peer reviewed: notes conflict. D2: journal not found; D3: Physics of Fluids 2024 per Semantic Scholar metadata (unconfirmed).
- Access: full text; no code.
- Summary: autoregressive DeepONet mapping a window of consecutive snapshots to the next one, rolled out with a sliding window. A multi-head non-local (self-attention) block in the CNN branch and sharpness-aware optimisers curb rollout error.
- Network: branch = inception-style CNN (1x1, 3x3, 5x5 encoders fused by 1x1 conv) + multi-head non-local block (1-9 heads); trunk = FNN on (x, y, next time); dot product.
- Inputs -> outputs: N_b = 6-11 consecutive snapshots of (u, v, p) on a 125 x 250 grid stacked along the channel axis (20 in an appendix) -> next snapshot; 4,000 rollout steps.
- Task/data: flow forecasting surrogate; simulated cylinder wake, Re = 1000. Vanilla rollout error grows from about 1e-5 to 1e-3; with a 9-head block or SAM/GSAM it stays near 1e-5 (215 s versus 26 s inference).
- Surfaced by: D2 (query on CNN-DeepONet / Conv-DeepONet names), D3 (arXiv API title filter).

**A6. Nonparametric Estimation of Conditional Survival Function with Time-Varying Covariates Using DeepONet**
- Link: https://arxiv.org/abs/2505.22748
- Authors: Bingqing Hu, Bin Nan
- Peer reviewed: no journal reference found (preprint, May 2025). Access: full text; no repo.
- Summary: maps a time-varying covariate history to the log conditional hazard; a 1D-CNN branch with causal padding is reported better than an FNN branch (qualitative).
- Network: branch = two blocks of Conv1D (16 filters) + max-pooling with causal padding, then one FC layer; trunk = single-layer FNN on time; dot product with p = 10.
- Inputs -> outputs: covariate history on 250 grid points, future values masked to 0 for each query time -> log conditional hazard, integrated to a survival function.
- Task/data: survival analysis; simulated and real ADNI data (849 participants), but the ADNI analysis used an FNN branch, not the CNN.
- Surfaced by: D2 (query on convolutional branch with time series / signals).

**A7. BP-DeepONet: A new method for cuffless blood pressure estimation using the physcis-informed DeepONet** (title spelling as on arXiv)
- Link: https://arxiv.org/abs/2402.18886
- Authors: Lingfeng Li, Xue-Cheng Tai, Raymond Chan
- Peer reviewed: no journal reference found (preprint, Feb 2024). Access: full text (D2); search snippet only (D5). No code.
- Summary: physics-informed DeepONet predicting arterial blood-pressure waveforms from ECG/PPG segments, constrained by 1D Navier-Stokes, periodicity and a Windkessel boundary.
- Network: branch = 1D convolutional ResNet followed by a bidirectional LSTM, outputting two latent vectors; trunk = FC ResNet with sin/cos time features; dot products for pressure and flow.
- Inputs -> outputs: non-overlapping 4-second ECG + PPG segments; (z, t) -> pressure and flow along an artery segment.
- Task/data: signal-to-waveform estimation (not forecasting); real clinical data (MIMIC, about 12,000 subjects). Waveform MAE 4.406 mmHg. No baseline table in the text read.
- Surfaced by: D2 (same query as A6), D5 (hemodynamics query, snippet).

**A8. A Physics-Informed Multi-Modal Operator Network for Continuous Blood Pressure Estimation from Photoplethysmography and Electrocardiogram (PIMMONet)**
- Link: https://ieeexplore.ieee.org/document/11565993 ; https://doi.org/10.1109/scecs69812.2026.11565993
- Authors: Mufang Zhen, Chao Zhang, Zhiqiang Li, Bin Wang
- Peer reviewed: yes (conference), 2026 International Conference on Sensor-Cloud and Edge Computing System (SCECS), 8-10 May 2026, Xuzhou; added to Xplore 24 June 2026.
- Access: full text, partial (IEEE Xplore HTML; sections II and III read in full, introduction in part, related work not read), upgraded in round four by D16 from abstract only. Tables I-IV are images; numbers below are those repeated in the text. Code: not found.
- Summary: a 2-second PPG/ECG window is mapped to arterial pressure P(x,t) and flow Q(x,t) along a forearm artery. **Not a forecasting model**: it is signal-to-signal estimation within the same window. Four loss terms add a 1D momentum-equation residual, a Windkessel outlet condition and a periodicity condition to the data loss ([IEEE Xplore](https://ieeexplore.ieee.org/document/11565993)).
- Network: branch = "CR-UNet": encoder of residual blocks with circular padding, each ending in a temporal attention module adapted from CBAM; "At the deepest encoder level, a Bi-LSTM replaces the standard convolutional block so that the bottleneck can aggregate information across the full input window"; decoder of dilated residual blocks with skip connections. It outputs two coefficient vectors b_P and b_Q. Trunk = residual MLP on [x, t, sin and cos of 2 pi k t / delta for k = 1..3], delta = cardiac cycle length. Combination: inner products, P(x,t) = b_P . t(x,t), Q(x,t) = b_Q . t(x,t) (one trunk, two branch output vectors). p not stated.
- Inputs: branch = PPG and ECG, window of 250 samples at 125 Hz (about 2 s); trunk = position along the artery x in [0, L] and time t with three harmonics. L = 2.5 dm and delta = 0.75 s are fixed constants for all subjects; the paper does not discuss heart-rate variation.
- Outputs: pressure and flow fields over the same window; supervised only at the outlet x = L against the measured arterial blood pressure waveform. SBP/DBP are derived from the waveform.
- Task/data: estimation; real data (MIMIC-III records with simultaneous PPG, ECG and invasive ABP; 487 subjects split at subject level 342/48/97). Results: SBP/DBP MAE 3.46/2.38 mmHg; better than ROCKET by 2.86 (SBP) and 1.90 (DBP) mmHg MAE; other baselines (PPG2ABP, spectrogram AlexNet with Siamese calibration, AdaBoost) have values only in an image table. Ablations: without physics terms 5.46/3.63; without temporal attention 3.59/2.63; without trunk coordinates and time encoding ("reducing the model to a branch-only regressor") RMSE up by about 0.3-0.4 mmHg; replacing CR-UNet by an "equivalent-capacity CNN+BiLSTM" branch 6.99/4.54. Mean error SBP -1.53 +/- 5.74, DBP 0.80 +/- 3.34 mmHg.
- Surfaced by: D9 (Q-OA1; ecg, blood pressure); D16 (browser pass, URL opened https://doi.org/10.1109/scecs69812.2026.11565993).

**A9. A physics-informed Temporal-Spatial gated Kolmogorov-Arnold network for real-time response prediction of floating structures (P-DeepGKAN)**
- Link: https://doi.org/10.1016/j.oceaneng.2026.124767
- Authors: Lihua Liu, Chengwei Zhu, Zhixin Zhao, Yunlong Ma, Dianzi Liu, Fushun Liu
- Peer reviewed: yes, Ocean Engineering 353 (2026) 124767 (confirmed by D8). Access: abstract only.
- Summary: integrates TCN, GRU and KAN modules into a DeepONet with high/low-frequency separation and physics losses (Cummins-equation residual, initial conditions, frequency-domain consistency). R2 gains of 3% (displacement) and 24% (acceleration); about 2400x speed-up. D2 calls it the only verified TCN-in-DeepONet paper.
- Network: TCN + GRU + KAN within DeepONet; placement in branch versus trunk not found.
- Inputs -> outputs: wave / wind load time histories (details not found) -> displacement and acceleration.
- Task/data: response prediction; trained on OrcaFlex simulations; the abstract mentions comparison with experimental test results.
- Surfaced by: D2 (TCN query), D7 (KAN query), D8 (venue confirmation); a snippet-only lead in D4.
- Round-three addition (D11, fuller abstract in the UEA repository record https://ueaeprints.uea.ac.uk/id/eprint/102337; accepted manuscript embargoed until 23 February 2028): ablations show the physics constraints, the GRU module and the high/low-frequency separation each contribute; the model extrapolates stably for short horizons beyond the training window. Still not found: whether TCN and GRU sit in branch or trunk, window length, and any TCN-versus-GRU-only number. Access remains abstract only.

**A10. DVL-DeepONet: A Physics-Guided Operator Learning for Resilient Underwater Navigation**
- Link: https://arxiv.org/abs/2606.23502 ; journal ref. Ocean Engineering 366 (2026) 127766
- Authors: Arup Kumar Sahoo, Itzik Klein
- Peer reviewed: yes (Ocean Engineering 2026, per the arXiv journal reference).
- Access: full text + code (https://github.com/ansfl/DVL-DeepONet; dataset https://github.com/ansfl/A-KIT).
- Summary: maps short windows of Doppler velocity log beams (and optionally IMU) to the vehicle velocity vector, including a missing-beam recovery variant with a mask channel.
- Network: branch = 1-D CNN (conv 32/64/64) -> 128-d latent; trunk = MLP (64/128/128, tanh) on one normalised time coordinate; fusion by element-wise multiplication followed by an MLP head (not a plain dot product).
- Inputs -> outputs: window of W samples x 10 channels (or 4, or beams + missing-beam mask + IMU); the table lists W = 2 but the ablation finds W = 10 best (inconsistent) -> velocity vector, single step.
- Task/data: velocity estimation; real sea trials (Snapir AUV, 13 trajectories) with synthetic noise added. VRMSE 0.105 / 0.096 / 0.108 m/s versus least squares 0.129 and LSTM-based MissBeamNet 0.183.
- Surfaced by: D9 (Q-AX1; sensor, temporal, missing).

**A11. An enhanced model based on deep operator network for very short-term forecasting of ship motion (FMD)**
- Link: https://doi.org/10.1063/5.0218666
- Authors: Jinxiu Zhao, Yong Sheng Zhao
- Peer reviewed: yes, Physics of Fluids, Aug 2024. Access: abstract only.
- Summary: "Fourier Transform and Multilayer Perceptron-net enhancement based on DeepONet": ship motion is learned in both time and frequency domains. MSE 11.78% to 33.10% lower than plain DeepONet; more than 30% at longer step lengths.
- Network: branch learns temporal features of historical motion; the trunk performs Fourier filtering (filter frequency hand-set, per the follow-up A12); an MLP-net adds detail. Fusion not found.
- Inputs -> outputs: historical ship-motion series (window not found) -> multi-step future motion.
- Task/data: forecasting; real experimental ship-model (tank) motion data.
- Surfaced by: D8 (Lu et al. citing list; forecast, historical), D9 (Q-OA1; ship motion); it resolves an unverified D7 lead.

**A12. A fully adaptive time-frequency coupling model using self-attention mechanism based on deep operator network for very short-term forecasting of ship motion (TFD)**
- Link: https://doi.org/10.1063/5.0234375
- Authors: Jinxiu Zhao, Yong Sheng Zhao, Li Zou
- Peer reviewed: yes, Physics of Fluids, Oct 2024. Access: abstract only.
- Summary: replaces FMD's hand-set Fourier filter with multi-head self-attention in the trunk so the model learns which frequencies matter. MSE down by up to 64.72% versus DeepONet and 52.45% versus FMD (averages 55.57% / 42.47%).
- Network: branch = time-domain history encoder; trunk = frequency-domain representation + multi-head attention. Fusion not found.
- Inputs -> outputs: historical ship motion -> future motion over a horizon (lengths not found).
- Task/data: forecasting; real experimental data (University of Iowa experimental tank).
- Surfaced by: D8, D9.

**A13. Phase-resolved prediction of floating photovoltaic platform responses in long-crested waves: A neural operator approach (Cascade FNO-DeepONet)**
- Link: https://doi.org/10.1016/j.joes.2026.07.009
- Authors: Yaokun Zheng, T. B. Zhang, Zhiliang Lin
- Peer reviewed: yes, Journal of Ocean Engineering and Science, 2026. Access: abstract only.
- Summary / network: branch = 1D Fourier Neural Operator over the upstream wave record; trunk with Fourier time embeddings and a hierarchical cascade inside the trunk (Wave -> Kinematics -> Tension) following the physical causal chain. Fusion not stated. Beats LSTM and vanilla DeepONet.
- Inputs -> outputs: upstream wave-elevation series; time queries -> heave, pitch and mooring tension over a 30 s horizon (7.65 ms inference); accuracy holds from 10 Hz down to 2 Hz sampling.
- Task/data: response forecasting; simulated (OrcaFlex). NSE 0.709 (tension), above 0.95 (heave, pitch).
- Surfaced by: D8, D9.

**A14. FNO-DeepONet for real-time phase-resolved wave prediction from sparse experimental wave gauge measurements**
- Link: https://doi.org/10.2139/ssrn.6913240
- Authors: Yaokun Zheng, Tao Zhang, Alistair G.L. Borthwick, Zhiliang Lin
- Peer reviewed: no (SSRN preprint, 2026). Access: abstract only (Crossref).
- Summary / network: branch = multi-channel temporal FNO over upstream gauge histories "embedded in a padded angular layout"; trunk = Fourier-feature network decoding future time and target-coordinate queries. Fusion not stated.
- Inputs -> outputs: upstream gauge histories (window not found); (future time, target coordinate) -> free-surface elevation at up to 224 gauges for 34 future steps (about 3.31 ms).
- Task/data: wave forecasting; real experimental data (FLOATECH multidirectional wave database). Multi-target misfits near 0.04.
- Surfaced by: D8 (Lu et al. citing list; real-time).

**A15. From Classical Models to Neural Operators: A Study on Mooring Tension Prediction for Floating Offshore Wind Turbine (MIONet-ATT)**
- Link: https://doi.org/10.18057/ijasc.2025.21.4.8 ; https://www.ascjournal.com/down/vol21no4/Vol21no4_8.pdf
- Authors: Lang-Wei Zhong, Yu-Ping Lan, Xi-Wei Tang, Wei Huang, Jian-Wen He, Si-Wei Liu
- Peer reviewed: yes, Advanced Steel Construction 21(4), 357-366, 2025. Access: full text; no repository URL.
- Summary: benchmarks DNN, LSTM, GRU, Transformer and a local-attention Transformer against DeepONet and a new MIONet-ATT. The local-attention Transformer and MIONet-ATT are best; in one table MIONet-ATT has RMSE 31.65 kN, R2 0.961 versus LSTM 52.60 kN, 0.913.
- Network: two FC branch networks (platform position; velocity from first-order differencing) combined by a self-attention mechanism instead of MIONet's plain product, then a dot product with the trunk.
- Inputs -> outputs: sliding windows of 6-DOF platform motion and its finite-difference velocity (window length not extracted); trunk = "position of the output point" -> mooring-line tension series.
- Task/data: virtual sensing; simulated (OpenFAST and OrcaFlex).
- Surfaced by: D8 (Lu et al. citing list; transformer, attention).

**A16. ONET: Operator network for randomized and robust battery health estimation using operation condition and cycling data matching**
- Link: https://doi.org/10.1016/j.jpowsour.2026.239592 ; full text https://research.chalmers.se/publication/551012/file/551012_Fulltext.pdf
- Authors: Hang Hu, Chen Liang, Xinghao Huang, Huadong Mo, Changfu Zou, Shengyu Tao
- Peer reviewed: yes, Journal of Power Sources 672 (2026) 239592 (confirmed by D8).
- Access: full text, pages 1-5 (D5); abstract only (D2). Code not found.
- Summary: branch/trunk operator network for state-of-health estimation (not forecasting) from short partial charging segments. It inverts the usual roles: the trunk takes the measured sequence and the branch the operating conditions. D2 could not confirm DeepONet lineage from the abstract; D5's full-text read found it cites the operator-network universal approximation paper.
- Network: two fully connected networks fused by inner product or by an attention-based multi-feature fusion module (AMFF-ONET); model under 230 KB.
- Inputs -> outputs: trunk = 10 incremental-capacity points from a 0.2 V moving window; branch = [V_start, V_end, C_rate, temperature, chemistry] -> scalar SOH.
- Task/data: state estimation; real (Tongji Battery Dataset, 121 cells). MAE 0.438%, R2 0.991.
- Surfaced by: D2 (battery transformer query), D5 (query "DeepONet battery state of health remaining useful life prediction"), D8.

**A17. SWIN-DeepONet: A Swin Transformer Enhanced DeepONet for Learning Wave Dynamics**
- Link: https://research.manchester.ac.uk/en/publications/8670cc04-da84-4719-b8fb-a5233056ba5c ; full text (not read) https://openreview.net/pdf?id=JkYRGD09ez
- Authors: Parth Sethi, Tim Tang, Miguel Beneitez Galan, Anirbit Mukherjee
- Peer reviewed: workshop paper, "Foundation Models for Social Good" workshop at IJCAI-ECAI 2026 (poster, 16 Aug 2026); venue resolved in round three by D14.
- Access: abstract / research-portal summary only (OpenReview returned a browser-verification challenge to every automated request).
- Summary / network: replaces the MLP branch with a Swin Transformer encoder; the 1-D input profile is lifted into a 2-D token grid and processed with shifted-window self-attention. Evaluated on single-step and autoregressive rollout prediction of wave-height envelopes governed by the modified nonlinear Schroedinger equation; 24.3% lower average rollout MSE and 16.0% lower final relative L2 error than Fourier-feature DeepONet baselines (portal summary).
- Inputs -> outputs: 1-D wave profile -> short-horizon prediction of wave envelopes. Number of input frames and data source: not found.
- Task/data: PDE surrogate; data type not stated (listed among simulated-data entries in D9).
- Surfaced by: D9 (Q-OA1; autoregressive, rollout, transformer); D14 (venue and open-PDF location).
- Round-three additions (D12, OpenReview record https://openreview.net/forum?id=JkYRGD09ez and repository): OpenReview lists the venue string "FSG 2026 Oral" (D14's research-portal read says poster; the notes differ) with authors Parth Sethi, Miguel Beneitez, Tianning Tang, Anirbit Mukherjee. The full abstract adds that "erstwhile strong baselines like the DINO entirely fail on this task". Code: https://github.com/pxeedust/SWIN-DeepONet (README: Nx = 1666 for the Fourier-feature / SWIN comparison; raw data not included). Data are simulated (modified nonlinear Schroedinger equation). The PDF itself was not read by either direction.

**A18. Power System Transient Trajectory Prediction via Topo-DeepONet with Adaptive Graph Attention**
- Link: https://ieeexplore.ieee.org/document/11759573 ; https://doi.org/10.1109/icicr69256.2026.00156
- Authors: Shengtao Yang, Bin Zhang, Yu Xia, Weiyong Yang, Baohua Sun, Chuanlu Zhou
- Peer reviewed: yes (conference), 2026 3rd International Conference on Intelligent Computing and Robotics (ICICR), 12-14 June 2026; added to Xplore November 2026.
- Access: full text, partial (IEEE Xplore HTML; sections II-IV read, tail of section IV and conclusion truncated), upgraded in round four by D16 from abstract only. Tables are images and were not read. Code: not found.
- Summary: **not a history-input model**. It predicts generator rotor-angle trajectories after a fault directly from the pre-fault state. A graph-attention module that mixes topology-masked and global attention turns the initial power-flow snapshot, admittance matrix, machine parameters and fault description into a feature vector that feeds an MLP branch; the trunk gets time ([IEEE Xplore](https://ieeexplore.ieee.org/document/11759573)).
- Network: delta(t) = <g(h(x0, Y, D, F)), f(t)>. h = adaptive graph attention module (Laplacian positional encoding; per-head attention score with an edge-feature bias; local attention masked by adjacency plus global attention; fusion weights generated from edge features; residual and layer norm). Branch g = MLP on the graph feature; trunk f = MLP "of analogous architecture" on "the time indices of the predicted sequence"; "The final transient trajectory is obtained via the dot product". No sequence model. Sizes not stated.
- Inputs: node features = initial power flow (P, Q, voltage magnitude, angle) and dynamic parameters (inertia, reactance); edge features = real and imaginary parts of pre- and post-fault admittance; fault type, location and time encoded in edges and connectivity. Trunk = time. The authors argue the original DeepONet input-function sampling is "infeasible because omega itself is a variable to be solved for".
- Outputs: rotor angle delta(t) over a 10-second post-fault horizon in one shot.
- Task/data: surrogate; simulated (ANDES; IEEE 14-bus and 39-bus; about 2,000 samples per system, 8:1:1 split, plus a test set of about 500 samples with finer perturbation steps). Baselines: GCN-DeepONet, GAT-DeepONet, Graph Transformer-DeepONet. Results in text: MAPE 1.98% on 14-bus (equal to GT-DeepONet); MAPE 7.86% on 39-bus, "outperforming GT-DeepONet by a relative margin of 6.4%".
- Surfaced by: D8 (citing lists of Lu et al. and DeepONet-Grid-UQ), D9; D16 (browser pass, URL opened https://doi.org/10.1109/icicr69256.2026.00156).

#### Attention and fusion variants demonstrated on non-sequential inputs (designs that transfer to histories)

**A19. Learning Operators with Coupled Attention (LOCA)**
- Link: https://arxiv.org/abs/2201.01032 ; https://jmlr.org/papers/v23/21-1521.html
- Authors: Georgios Kissas, Jacob H. Seidman, Leonardo Ferreira Guilhoto, Victor M. Preciado, George J. Pappas, Paris Perdikaris
- Peer reviewed: yes, JMLR 23(215):1-63, 2022.
- Access: full text + code (https://github.com/PredictiveIntelligenceLab/LOCA) in D2; abstract only in D6.
- Summary / network: input function -> wavelet scattering transform -> MLP giving n feature vectors; query location -> positional encoding -> score network coupled across queries by a kernel integral and passed through softmax; the output is a softmax-attention-weighted average of the input features, replacing the dot product. Attention is over query locations, not input tokens.
- Inputs -> outputs: discretised input function; query y -> output function value.
- Task/data: operator regression; simulated benchmarks plus a real-data climate task (daily surface air temperature -> surface air pressure, train 2000-2005, test 2005-2010; dataset source not named). Best on the climate task versus DeepONet and FNO.
- Surfaced by: D2 (seed check), D6; used as a D8 seed.

**A20. Disentangling Attention in Deep Operator Learning: A Controlled Study of Data-Driven and Physics-Informed Architectures**
- Link: https://arxiv.org/abs/2609.04407
- Authors: Amar Alem Koric, Qibang Liu, Seid Koric
- Peer reviewed: no (preprint, Sep 2026). Access: full text (D2); abstract only (D6). Code promised on acceptance.
- Summary: controlled ablation of five DeepONet variants isolating per-sensor tokenisation, branch self-attention and cross-attention fusion. Tokens + cross-attention cut classical DeepONet mean relative L2 error by 2.4-28.0x in all six cases; branch self-attention with dot-product fusion alone is inconsistent (hurts both 1D problems).
- Network: latent width 128, 4 heads; V1 MLP branch + dot product; V2 per-sensor tokens + cross-attention (query = trunk output + positional encoding); V3 tokens + self-attention, pooled, dot product; V4 V2 + global context; V5 self- + cross-attention.
- Inputs -> outputs: spatial input functions at 100 / 101 / 1024 sensors (not time-ordered histories) -> solution at query.
- Task/data: PDE surrogates; synthetic.
- Surfaced by: D2 (query "DeepONet self-attention branch history input arXiv"), D6.

**A21. Efficient Transformer-Inspired Variants of Physics-Informed Deep Operator Networks (T-DeepONet)**
- Link: https://arxiv.org/abs/2509.01679
- Authors: Zhi-Feng Wei, Wenqian Chen, Panos Stinis
- Peer reviewed: no (preprint, Sep 2025). Access: full text; code on acceptance.
- Summary / network: six variants that inject the query coordinate into the branch and/or input-function information into the trunk ("bidirectional cross-conditioning"). No Q/K/V or softmax; the inner product is kept. It is not a transformer-branch model.
- Inputs -> outputs: fixed-sensor spatial functions -> solution at query.
- Task/data: physics-informed PDE surrogates; no data (advection, diffusion-reaction, Burgers, KdV).
- Surfaced by: D2 (query on T-DeepONet / Transformer-DeepONet names).

**A22. Beyond Affine Reconstruction: Multi-Resolution Transformer DeepONets for the Radiative Transfer Equation**
- Link: https://arxiv.org/abs/2610.33668
- Authors: Tanguy Azema, Marc Bocquet, Fatiha Nmira, Xiaoyi Lu, Jean-Louis Consalvi, Sibo Cheng
- Peer reviewed: no (preprint, Oct 2026).
- Access: full text + code (https://github.com/Tanguy10/Transformer-DeepONets-for-the-radiative-transfer-equation), upgraded in round three by D14 from abstract only.
- Summary / network: Perceiver encoder (patch tokens -> one cross-attention block from N learned latent tokens -> Transformer blocks) and a cross-attention decoder on Fourier-lifted queries with an MLP head (non-affine in the latent); best N = 4, D = 128 (1,846,787 parameters).
- Inputs -> outputs: two-channel image (temperature, absorption coefficient); query (x, y, angle) -> radiative intensity. There is no time-sequence input: each snapshot is an independent steady problem.
- Task/data: surrogate; simulated (6,001 OpenFOAM pool-fire snapshots, 4,200 / 900 / 901). Relative L2 on intensity 4.40% versus 5.69% (PCA-DeepONet) and 6.31% (AE-DeepONet).
- Surfaced by: D2; D14 (full-text upgrade).

**A23. NOMAD: Nonlinear Manifold Decoders for Operator Learning**
- Link: https://arxiv.org/abs/2206.03551 ; https://neurips.cc/virtual/2022/poster/53042
- Authors: Jacob Seidman, Georgios Kissas, Paris Perdikaris, George Pappas
- Peer reviewed: yes, NeurIPS 2022. Access: abstract only / search snippet. Code not found.
- Summary / network: replaces the linear branch-trunk product with a nonlinear decoder taking the branch latent concatenated with the query coordinate.
- Inputs -> outputs: encoded input function + query -> output value. Task/data: operator learning benchmarks (details not read).
- Surfaced by: D2 (seed check), D6.

**A24. HyperDeepONet: learning operator with complex target function space using the limited resources via hypernetwork**
- Link: https://arxiv.org/abs/2312.15949
- Authors: Jae Yong Lee, Sung Woong Cho, Hyung Ju Hwang
- Peer reviewed: yes, ICLR 2023. Access: abstract only.
- Summary / network: a hypernetwork takes the input-function encoding and generates the weights of the target (trunk) network, so the input conditions all trunk weights rather than last-layer coefficients.
- Inputs -> outputs: sensor values -> hypernetwork; query -> generated network -> output value. Task/data: not read in detail.
- Surfaced by: D2, D6.

**A25. Improved architectures and training algorithms for deep operator networks (modified DeepONet)**
- Link: https://arxiv.org/abs/2110.01654
- Authors: Sifan Wang, Hanwen Wang, Paris Perdikaris
- Peer reviewed: yes, Journal of Scientific Computing 2022 (per OSTI record). Access: abstract + code (https://github.com/PredictiveIntelligenceLab/ImprovedDeepONets).
- Summary: NTK analysis and adaptive re-weighting; 10-50x accuracy improvement for physics-informed DeepONets.
- Network [background, not re-verified]: two extra encoders, one on the input function and one on the query, whose outputs are mixed into every hidden layer of branch and trunk by gated interpolation (early fusion before the dot product).
- Task/data: PDE surrogates.
- Surfaced by: D6.

**A26. FiLM-conditioned neural operators for high-fidelity parametric modeling of nonlinear dynamical systems**
- Link: https://doi.org/10.1016/j.aitf.2026.100068
- Authors: Chandan Kumar
- Peer reviewed: AI Thermal Fluids, 2026 (per OpenAlex). Access: abstract only.
- Summary / network: replaces the bilinear branch-trunk coupling by Feature-wise Linear Modulation layers; a fusion alternative, not a sequence encoder. Inputs, outputs and data: not found.
- Surfaced by: D8 (cites S-NOT).

**A27. Operator Learning for Loss Parameter Estimation in Dredging Operations** (subtitle: "To optimize the suction production on Trailing Suction Hopper Dredgers"; attention-interaction MIONet on sensor windows)
- Link: https://repository.tudelft.nl/file/File_5973ccfd-9594-445d-9278-b6841fedd4b1
- Authors: Marius Kielhöfer (TU Delft supervisor A. Heinlein; industrial partner Boskalis)
- Peer reviewed: no. MSc thesis (Applied Mathematics), TU Delft, 2025 (defended 23 October 2025).
- Access: full text (PDF converted to text; D11 read sections 4.2-4.4, 5.1-5.2, 6.1-6.2 and 7; D12 and D13 also read it). Code: not found.
- Summary: a "modified DeepONet" built on low-rank MIONet estimates a vacuum pressure-loss parameter in real time from on-board sensor time series. It adds layer-wise softmax attention between selected branch encoders and the trunk, a "local trunk" that encodes each time step independently, and a rolling-mean corrector that exploits a delayed (lagging) density sensor. A third route between "MLP on a window" and "sequence encoder": per-signal branches with learned cross-branch attention and a per-time-step trunk, at 63,523 parameters.
- Network: eight MLP branch encoders, one per sensor variable, plus an MLP trunk. At each hidden layer an encoder computes attention logits over a user-specified set of interacting encoders, applies a softmax and updates its hidden state as the weighted sum of the other encoders' first-layer encodings (an "intertwined DeepONet" is named as the fixed-weight precursor). Final fusion keeps the MIONet form: Hadamard product of branch features contracted with the trunk features, plus bias. No recurrent, convolutional or transformer sequence model; full self-attention is listed as future work.
- Inputs: eight sensor signals at 1 Hz (jet pumps, pump head, vacuum pressure, pipe velocity, draghead depth, angle, swell compensator, lagged mixture density), each given to its own branch as the vector of values over a sliding window of 100 s with stride 10 s. The trunk receives the time stamps of the same window (no spatial coordinate). Only the lagged-density branch interacts with the trunk.
- Outputs: the scalar loss parameter at every time step of the window; a rolling-mean error over a correction window ending at the latest available (delayed) ground truth is then subtracted.
- Task/data: real-time soft sensing and sensor-anomaly detection; real Boskalis vessel data (56 trips; 17 test trips) plus a simulated dataset built from real sensor readings. The notes describe the real-data use slightly differently: D11 says the model is trained on a simulated dataset built from real sensor readings and on real vessel data, and reports the test results below as real-data results; D12 says synthetic relations for the target parameter are used for controlled experiments and "a final section applies the model to real data"; D13 says training and the main results use a synthetic dataset built from real sensor readings plus expert-defined relations, and that only one section (6.4) evaluates on real vessel data. All three agree the inputs are real 1 Hz vessel sensor streams; whether the headline numbers have real or synthetic targets is therefore not settled by the notes. D12 adds that the task is real-time estimation (a prediction "for the past ten seconds, every ten seconds"), not forecasting, with 7,449 training and 3,247 test windows.
- Results: without the corrector, test RMSE falls 73.5% and R2 rises from 0.2647 to 0.9416 relative to the rolling-mean baseline (better on all 17 trips); the corrector lowers test RMSE from 0.0148 to 0.0094. The thesis states the local trunk outperforms the global trunk and that the model outperforms classical DeepONet and MIONet (numbers in an appendix that was not read).
- Surfaced by: D11 (web query: DeepONet "soft sensor" OR "virtual sensor" industrial process time series deep operator network); D12 (web search over thesis repositories: DeepONet forecasting real data thesis site:diva-portal.org OR site:ntnuopen.ntnu.no OR site:repository.tudelft.nl OR site:research-collection.ethz.ch); D13 (web query: "DeepONet" OR "deep operator network" "soft sensor" industrial process data prediction).

**A28. DeepOFormer: Deep Operator Learning with Domain-informed Features for Fatigue Life Prediction**
- Link: https://arxiv.org/abs/2503.22475 ; proceedings DOI https://doi.org/10.1109/case58245.2025.11163945
- Authors: Chenyang Li, Tanmay Sunil Kapure, Prokash Chandra Roy, Zhengtao Gan, Bo Shen
- Peer reviewed: yes. Confirmed in round four by D18 on IEEE Xplore (https://ieeexplore.ieee.org/document/11163945): 2025 IEEE 21st International Conference on Automation Science and Engineering (CASE), 17-21 Aug 2025, Los Angeles; DOI 10.1109/CASE58245.2025.11163945. The proceedings abstract matches the numbers below; the body was not re-read. (D15 read the arXiv version and had recorded it as a preprint.)
- Access: full text (D15); abstract only in D11. Code: not found.
- Summary: formulates S-N curve prediction as operator learning; a TabTransformer-style encoder replaces the branch MLP and empirical fatigue-model features are added to the trunk input. R2 = 0.9515 on 54 experimental S-N curves versus 0.87 (DeepONet + transformer without domain features) and 0.82 (plain DeepONet). The transformer encodes tabular material features, not a time history.
- Network: branch = column embedding + 2 transformer blocks (3 heads, head dimension 48) over the categorical feature, concatenated with layer-normalised continuous features, then MLP to p = 16; trunk = 2-layer MLP x 64, LeakyReLU; dot product plus bias.
- Inputs -> outputs: branch = [UTS, TYS, fatigue strength, temper, R]; trunk = [stress amplitude, its cube, and Stussi, Weibull and Pascual-Meeker features] -> log fatigue life.
- Task/data: fatigue-life regression; real (257 fatigue tests on seven aluminium alloys).
- Surfaced by: D11 (web query: DeepONet "remaining useful life" prediction operator network degradation); D15 (arXiv API all:deeponet).

**A29. FastDON: Fastformer-DeepONet for chaotic time series (code; paper not located)**
- Link: https://github.com/alukaduos/fastformer-deeponet-cts-pred
- Authors: GitHub user "alukaduos"; paper authors not found.
- Peer reviewed: not found. The repository description names a paper, "Fastformer-DeepONet for Direct Multi-Step Forecasting of Noisy Chaotic Time Series via Time-Shift Operator Learning", but gives no citation and a web search found nothing. Status: code with an unlocated paper.
- Access: full code (README and one main script read).
- Summary: a Fastformer (additive-attention) module is placed in front of a DeepONet to forecast scalar chaotic series many steps ahead in one shot, with and without observation noise.
- Network (from the code): the history is turned into a delay embedding (embedding dimension 12, delay 3 for Lorenz); the embedded tokens pass through one Fastformer layer; the attention output is added back to the original input as a residual; this vector is the branch input of a standard unstacked DeepONet (FNN branch and trunk, width 128; trunk input 1-dimensional); einsum merge.
- Inputs: delay-embedded past window of the scalar series into attention + branch; the prediction-step location into the trunk.
- Outputs: the series at all horizon steps at once (36 for Lorenz, 100 for Mackey-Glass); direct multi-step, no recursion.
- Task/data: forecasting; simulated (Lorenz, Mackey-Glass; clean and noisy).
- Surfaced by: D12 (GitHub API README search: deeponet time series forecasting).

**A30. A Deep Transfer Operator Learning Method for Temperature Field Reconstruction in a Lithium-Ion Battery Pack (PIAN)** (new in round four)
- Link: https://ieeexplore.ieee.org/document/10462637 ; https://doi.org/10.1109/TII.2024.3369708
- Authors: Yuchen Wang, Can Xiong, Changjiang Ju, Genke Yang, Yu-wang Chen, Xiaotian Yu
- Peer reviewed: yes, IEEE Transactions on Industrial Informatics, vol. 20, issue 6, 2024.
- Access: full text, partial (IEEE Xplore HTML body: problem formulation, start of the method section, and sections V-VII read in full; the physics-loss and domain-adaptation subsections were seen only as keyword sentences; equations and Tables I-IV not read, because Xplore paused access). Code: not found.
- Summary: reconstructs the surface temperature field of a water-cooled LFP battery pack (64 grid points) from a few sensors placed by POD + QR. Built "under the DeepONet framework", with both sub-networks replaced by Transformers, a thermal-PDE loss, and a domain-adversarial classifier for transfer between operating conditions. Sensor readings from previous time windows are fed in as a time series. A history-input model used for current-time estimation: **reconstruction, not forecasting** ([IEEE Xplore](https://ieeexplore.ieee.org/document/10462637)).
- Network: "As the multilayer perceptron (MLP) structure of vanilla DeepONet cannot fully leverage temporal and spatial information, we ... introduce the architecture of Transformer". Trunk = Transformer blocks on the query coordinate (the surface coordinate extended by a time coordinate, which is what allows the PDE residual), split into an encoder and a decoder part for the domain-adaptation step. Branch = Vision Transformer: "the image is reshaped into a sequence of patches using a 3×3 kernel filter", with 1-D learnable position embeddings. A fully connected layer lifts the combined hidden state to the output. Domain classifier = three fully connected layers of 1024 units. Best model: 3.16 M parameters. Layer counts and widths are in an image table (not read).
- Inputs: "Considering the time-delay characteristics of the physical system, we incorporate information from the previous time windows"; "the input in this problem is treated as a time series, and historical data are used to capture temporal dynamic characteristics"; each time step's sensor values are "treated as a 1-channel image". Sampling interval 1 min. Number of past windows: symbol lost in extraction, not found. At test time the model also receives "voltage, current, ambient temperature, and water temperature". Trunk input: surface coordinates plus time.
- Outputs: temperature at any queried surface point at the current time step (mesh-free); "a single time step within 0.048 s on an RTX 3090".
- Task/data: field reconstruction; real laboratory data (energy-storage platform with prismatic LFP packs and a grid of temperature sensors; "six distinct energy storage operating conditions ... Each condition consists of 15 cycles"; per condition 10 cycles train, 2 validation, 3 test, random). Baselines: MLP, U-Net and Vision Transformer. Results: the text says PIAN "outperforms existing state-of-the-art deep learning methods" on all six conditions and in a 0.5 C -> 1 C transfer test; no numbers are available from the text (tables not read).
- Caveats (D19 reader): no vanilla-DeepONet, LSTM or sequence-model baseline; the U-Net and ViT baselines appear to get a single frame, so the gain from the history window is not isolated; random cycle-level split within the same conditions.
- Surfaced by: D19 (IEEE Xplore full-text search B = deeponet OR "deep operator network", rank 149 of 514; also in B AND "time series", B AND forecasting, B AND "state of charge", B AND historical). The title has "operator learning" but neither "DeepONet" nor a sequence-model word.

**A31. Real-time reconstruction of 3D temperature field of Li-ion Battery Modules from Sparse Sensor via Improved Operator Neural Network (ATT-DeepONet)** (new in round four; follow-up of A30)
- Link: https://ieeexplore.ieee.org/document/11487455 ; https://doi.org/10.1109/CAC67268.2025.11487455
- Authors: Mingjun Jiang, Changjiang Ju, Xinyu Wang, Xiaogang Luo, Xiaoyong Xu, Cheng Zhao
- Peer reviewed: yes (conference), 2025 China Automation Congress (CAC).
- Access: full text (IEEE Xplore HTML body: sections II-V read in full, introduction as keyword sentences; Tables 2 and 4 not read). Code: not found.
- Summary: reconstruction of the 200-point 3D temperature field of a cylindrical LFP module from six sensors. The DeepONet's MLPs are replaced by Transformer blocks with multi-head self-attention; the branch receives the sensor readings of the previous time steps together with pack-level operating variables; per-time-step branch-trunk products are concatenated and passed through a linear layer. Shares an author, the sensor-placement idea and wording with A30, so the two are one design family: attention in both sub-networks, a stack of past sensor frames as the branch input, estimation of the present field. **Not forecasting** ([IEEE Xplore](https://ieeexplore.ieee.org/document/11487455)).
- Network: "we employed the Transformer framework to replace the simple fully connected neural network (FCNN) in the original design. We also modified the integration method of the two sub-networks to accommodate multi-time-step inputs." Fusion: "We adopted the dot product combination method from the original DeepONet, and to fully utilize the information in the time series, we obtained the final model output by concatenating results from different time steps and then applying a linear transformation." About 2.2 M parameters. Layer settings are in an image table (not read).
- Inputs: branch, per time step: state of charge, charge/discharge current, open-circuit voltage and ambient temperature, plus sensor positions and readings; "considering the time-delay characteristics of physical systems, we combine information from the previous m time windows"; "we set p=6, N=200, s=5, with a sampling interval of 0.3 minutes" (s = 5 is probably the number of past steps; the text does not define s). Trunk: spatio-temporal coordinates (x, y, z, t) of the points to be predicted.
- Outputs: temperature at all 200 grid points at the current time (about 0.05 s per field).
- Task/data: field reconstruction; simulated only (COMSOL 3D thermal model; one operating condition; six sensors). Results in text: "our model reduced MAE from 0.158 °C to 0.0658 °C, and the proportion of grid points with prediction errors greater than 0.5 °C sharply decreased from 12.06% to 0.15%"; the comparison model is named only in an image table (not read). Split not described in the text read.
- Surfaced by: D19 (IEEE Xplore full-text search B, rank 83 of 514). The title contains neither "DeepONet" nor a sequence-model word.

### 3. Causality and memory mechanisms

See also: A2 (causal convolution in the branch), A6 (causal padding + masking), V1 (random history masks), T14 (TI-DeepONet deliberately stays Markov).

**C1. A Causality-DeepONet for Causal Responses of Linear Dynamical Systems**
- Link: https://arxiv.org/abs/2209.08397 ; DOI 10.4208/cicp.OA-2023-0078
- Authors: Lizuo Liu, Kamaljyoti Nath, Wei Cai
- Peer reviewed: yes, Communications in Computational Physics 35(5):1194-1228, 2024 (D2, D4, D8). D3 recorded "venue not found".
- Access: full text (D2, D3, D4); search snippet only (D7). Code not found.
- Summary: builds causality and time-homogeneity (the convolution structure of the retarded Green's function) into the branch input. At query time t only samples up to t enter, shifted so the latest sample sits at the last input neuron and the front is zero-padded. Vanilla, POD- and multiscale DeepONets fail on the seismic problem (relative L2 about 1.0) while the causal version reaches 0.014-0.019. The ablation without the shift (convolution) structure was not accurate enough: masking alone is insufficient.
- Network: branch [4000]-[120]x2-[120], trunk [1]-[120]x2-[120], tanh, dot product; extra pairs {u = 0 -> x(0) = 0} enforce the initial condition.
- Inputs -> outputs: ground acceleration at 4000 time sensors (dt = 0.02 s), shifted and zero-padded; scalar time t -> roof displacement at t.
- Task/data: surrogate of a linear dynamical system; real earthquake records (PEER) as inputs, simulated responses (six-storey building, OpenSeesPy); 100 training records, 44 test records.
- Surfaced by: D2 (query "DeepONet CNN branch time history seismic response structural prediction"), D3, D4 (seed), D7; D8 seed (48 citing works).

**C2. Causal Deep Operator Networks for Data-Driven Modeling of Dynamical Systems (Causal-DeepONet)**
- Link: https://par.nsf.gov/servlets/purl/10491592 ; DOI 10.1109/SMC53992.2023.10394294
- Authors: Truong X. Nghiem, Thang Nguyen, Binh T. Nguyen, Linh Nguyen
- Peer reviewed: yes, IEEE SMC 2023, pp. 1136-1141 (D2, D4). D8 notes OpenAlex indexes only a TechRxiv 2023 preprint record for it (1 citation).
- Access: full text (accepted manuscript) in D4; abstract only in D2. Code not found.
- Summary: adds a "root" network for the initial condition and one independent branch network per discrete input sample, each gated by a time-shifted step or sigmoid function so branches for future inputs are switched off. Best and most consistent multistep accuracy versus a multi-output DNN, an RNN and the original DeepONet.
- Network: root net (x0) + m+1 branch nets c_i(u(t_i)) each multiplied by sigma_i(t) + trunk (t); p = (m+1)q; 1-3 hidden layers of 4-16 neurons.
- Inputs -> outputs: measured initial state; discrete inputs (supply-air temperature, air flow rate, outside temperature) at 5-minute sampling over the prediction horizon; query time -> room air temperature at future instants (R2 0.992, 0.987, 0.982, 0.978 at 4 future steps). D4 notes the "history" is the planned input sequence plus current state, not a window of past measurements.
- Task/data: multistep prediction for MPC; real (11-day HVAC experiment in a Northern Arizona University room).
- Surfaced by: D2 (building-energy transformer query), D4 (query "Causal-DeepONet temporal causality initial conditions building thermal dynamics"); snippet in D7.

**C3. Time-Invariant Neural Operators with Applications in Solving Time-Dependent PDEs (TINO, TrTINO, TC-DeepONet)**
- Link: https://arxiv.org/abs/2607.06188
- Authors: Zihan Zhou, Wenzhong Zhang, Lizuo Liu
- Peer reviewed: no (preprint, July 2026). Access: full text (first ~100k characters; appendix not read). Code not found.
- Summary: derives a DeepONet from a discretised time-invariant Volterra series. The branch takes time-delayed copies of the input (a time-delay network whose input layer is a trainable convolution) and the trunk depends on space only, so the operator is causal and time-invariant. Also defines a masked "time-causal DeepONet" (TC-DeepONet) as reference. The authors state masking alone gives causality but not time invariance.
- Network: TINO = sum_j branch_j(delayed inputs) x trunk_j(y); TrTINO adds the initial condition and a separate time network; SPOD variant replaces the trunk by POD modes.
- Inputs -> outputs: lagged samples of the input signal up to the current time (zeros for the future) -> field at (t_i, y); direct, no rollout.
- Task/data: surrogate; synthetic (1,000 train / 200 test). Time-and-1-D-space fitting MSE: TINO 5.09e-6, DeepONet 3.92e-5, TC-DeepONet 1.16e-5; FNO best on time-only fitting. Negative result: on a causal but not time-invariant problem SPOD-TrTINO is worse (2.17e-4 versus 7.78e-6 for POD-DeepONet).
- Surfaced by: D2 (Mamba/state-space query), D3 (arXiv API), D4 (forward citation of C1), D7.

**C4. A Data-Driven Model-Free Physics-Informed Deep Operator Network for Solving Nonlinear Dynamic Systems**
- Link: https://arxiv.org/abs/2602.19262
- Authors: Jieming Sun, Lichun Li
- Peer reviewed: no (preprint, Feb 2026). Access: full text (D4); abstract only (D3). Code not found.
- Summary / network: the branch takes x(0) and the control sequence only up to the query time; the trunk takes t. A separate feed-forward network learns short-term (n-step) dependence and supplies a physics loss in place of the unknown governing equation.
- Inputs -> outputs: initial state + control sequence u(0..t); t -> state at t.
- Task/data: simulated (pendulum, oscillator, jerk system).
- Surfaced by: D3 (arXiv API), D4 (Volterra / nonlocal-in-time query).

**C5. A Neural Operator based Hybrid Microscale Model for Multiscale Simulation of Rate-Dependent Materials**
- Link: https://arxiv.org/abs/2506.16918
- Authors: Dhananjeyan Jeyaraj, Hamidreza Eivazi, Jendrik-Alexander Troger, Stefan Wittek, Stefan Hartmann, Andreas Rausch
- Peer reviewed: not found (preprint, June 2025). Access: full text + code (https://github.com/Dhananjeyan-Github/Hybrid-AI-Model-for-rate-dependent-simulations).
- Summary: memory is carried by explicit internal variables passed between time steps; after the network predicts displacement the internal variables are advanced by the physical evolution ODE.
- Network: POD-DeepONet; branch (2 x 128, swish); trunk replaced by 16 POD modes.
- Inputs -> outputs: macroscale strain at step n+1 and POD coefficients of internal variables at step n -> displacement field.
- Task/data: simulated (2D FE RVE, 1,000 trajectories x 100 steps); about 100x speed-up.
- Surfaced by: D4 (query "DeepONet viscoelastic history-dependent material operator network").

**C6. A Bi-fidelity DeepONet Approach for Modeling Uncertain and Degrading Hysteretic Systems**
- Link: https://arxiv.org/abs/2304.12609
- Authors: Subhayan De, Patrick T. Brewick
- Peer reviewed: not found. Access: full text. Code not found.
- Summary / network: the branch receives the low-fidelity (pristine Bouc-Wen) response at m time points, the trunk t and uncertain parameters; the DeepONet predicts the discrepancy to the degrading high-fidelity response. Memory is carried by the low-fidelity physics model, not the network. Branch 3 x 50 or 3 x 100, trunk 2 x 50 or 2 x 100, p = 8-20.
- Task/data: simulated; one example uses the recorded 1940 El Centro accelerogram as excitation.
- Surfaced by: D4 (query "DeepONet hysteresis memory operator learning").

**C7. Magnetic Hysteresis Modeling with Neural Operators**
- Link: https://arxiv.org/abs/2407.03261
- Authors: Abhishek Chandra, Bram Daniels, Mitrofan Curti, Koen Tiels, Elena A. Lomonova
- Peer reviewed: D4 venue not found (manuscript marked accepted Nov 2024); D7 gives IEEE Transactions on Magnetics 2024. Access: full text + code (https://github.com/chandratue/magnetic_hysteresis_neural_operator).
- Summary / network: DeepONet with branch and trunk of 8 x 200, tanh, p = 25; the branch takes the whole H-field waveform, the trunk 198 sample points; output B field. No memory mechanism; DeepONet is flagged as not rate-independent, and the proposed rate-independent model is an FNO variant.
- Task/data: generated by a Preisach model identified from steel measurements (simulated but measurement-calibrated).
- Surfaced by: D4, D7; unverified lead in D1 and D3.

**C8. Dynamic hysteresis model of grain-oriented ferromagnetic material using neural operators**
- Link: https://arxiv.org/abs/2504.04863
- Authors: Ziqing Guo, Binh H. Nguyen, Hamed Hamzehbahmani, Ruth V. Sabariego
- Peer reviewed: not found. Access: full text. Code not found.
- Summary / network: DeepONet branch input = one full period of flux density B (500 samples) plus frequency (501 inputs); trunk = normalised time; output H(t). No history mechanism. FNO performed best.
- Task/data: real measured data (36 dynamic hysteresis loops from a single strip tester).
- Surfaced by: D4.

**C9. Characterizing nonlinear piezoelectric dynamics through deep neural operator learning**
- Link: https://doi.org/10.1063/5.0239160 ; open copy https://repository.tudelft.nl/file/File_237bd30e-e0b5-4cf6-9ce3-4c0e90634250
- Authors: Abhishek Chandra, Taniya Kapoor, Mitrofan Curti, Koen Tiels, Elena A. Lomonova
- Peer reviewed: yes, Applied Physics Letters 125, 262902 (2024).
- Access: full text (publisher PDF from the TU Delft repository), upgraded in round three by D11 from abstract only. Code: not found.
- Summary: learns the voltage-to-displacement hysteresis operator so that responses to unseen voltage profiles can be predicted; compares FNO and DeepONet with LSTM and GRU. History dependence is represented only by giving the branch the complete waveform (no state, no window).
- Network: standard unstacked DeepONet; branch and trunk fully connected, five hidden layers x 40, tanh, p = 100, dot product. A "constrained DeepONet" squares the output to enforce positivity for butterfly loops. No sequence model.
- Inputs: the whole voltage profile at 100 equidistant times in the branch; the time array of size 100 in the trunk.
- Outputs: displacement at the 100 time points.
- Task/data: simulated only (Bouc-Wen-type hysteresis ODEs; 2,000 voltage profiles, 1,000 / 1,000). Relative L2, sinusoidal case: FNO 5.62e-3, DeepONet 5.93e-2, LSTM 7.89e-1, GRU 7.99e-1; with 10% output noise 9.98e-2, 1.16e-1, 7.92e-1, 8.16e-1. Butterfly loops: FNO 7.73e-3, DeepONet 9.61e-2, constrained DeepONet 7.64e-2, LSTM 1.03, GRU 1.07.
- Related (excluded): the same group's follow-up neuro-symbolic operator uses an FNO; trained on sinusoids and tested on Gaussian-process voltages, DeepONet as baseline has relative L2 3.40 versus about 1.0e-2 for the proposed model (arXiv 2505.24578).
- Round-four note (D16): the TU/e portal record (https://research.tue.nl/en/publications/c687d532-1a4a-4820-a2a6-d6401dac1094) confirms the venue, the five authors and a CC BY licence; its PDF link (https://research.tue.nl/p/file/document/348164852/APL_Operator.pdf) opened as a save dialog and was not read, and the AIP page is behind a bot check. No content change.
- Surfaced by: D4; D11 (web query: DeepONet piezoelectric actuator hysteresis operator network rate-dependent); D16 (record check).

**C10. Deep neural operator for learning transient response of interpenetrating phase composites subject to dynamic loading**
- Link: https://arxiv.org/abs/2303.18055
- Authors: Minglei Lu, Ali Mohammadi, Zhaoxu Meng, Xuhui Meng, Gang Li, Zhen Li
- Peer reviewed: not stated on the arXiv version.
- Access: full text, upgraded in round three by D14 from abstract only. Code: none.
- Summary: a two-MLP DeepONet maps a 1 s strain history to force and stress histories. "Sequence-to-sequence" refers to feeding the whole sequence to the branch at once and evaluating the trunk on the whole time vector, not to a sequence model.
- Network: branch and trunk each five hidden layers (200, 200, 300, 200, 200), tanh, dot product.
- Inputs: strain history of 101 points (1 s at 0.01 s) into the branch; the fixed 101-point time vector into the trunk.
- Outputs: reaction force and normal stress versus time.
- Task/data: simulated (5,000 ABAQUS runs, 4,900 / 100). Mean force accuracy 98.04%, stress 98.18%; 89.56% on a longer random load, 92.81% on a sinusoid, 86.48% with 20% output noise.
- Surfaced by: D4; D14 (full-text upgrade).

**C11. Neural Operators for Stochastic Modeling of Nonlinear Structural System Response to Natural Hazards (DeepFNOnet)**
- Link: https://arxiv.org/abs/2502.11279
- Authors: Somdatta Goswami, Dimitris G. Giovanis, Bowei Li, Seymour M.J. Spence, Michael D. Shields
- Peer reviewed: Engineering Structures (as shown on the arXiv HTML). Access: full text + code (https://github.com/Centrum-IntelliPhysics/Neural-Operators-for-Natural-Hazards).
- Summary / network: FNN branch takes the full excitation (about 6,000 steps), trunk takes time; DeepFNOnet concatenates DeepONet predictions with the input and feeds an FNO. No causality mechanism.
- Task/data: simulated OpenSees responses to stochastic ground motions and wind loads (wind model calibrated to wind-tunnel data).
- Surfaced by: D4; snippet in D5, lead in D3.

**C12. Using Deep Operators to Create Spatio-temporal Surrogates for Dynamical Systems under Uncertainty (FExD)**
- Link: https://arxiv.org/abs/2506.11761
- Authors: Jichuan Tang, Patrick T. Brewick, Ryan G. McClarren, Christopher Sweet
- Peer reviewed: no (preprint). Access: full text. Code not found.
- Summary / network: branch (4 x 300) takes the full ground acceleration (100 points); branch output modulates each trunk layer; the trunk outputs 26 sensor locations at once. No causal or recurrent component.
- Task/data: simulated cable-stayed bridge, 30,000 realisations.
- Surfaced by: D4; noted as out of direction in D1.

**C13. Inferring electrochemical performance and parameters of Li-ion batteries based on deep operator networks**
- Link: https://arxiv.org/abs/2205.03508
- Authors: Qiang Zheng, Xiaoguang Yin, Dongxiao Zhang
- Peer reviewed: yes, Journal of Energy Storage 65:107176, 2023. Access: abstract only (arXiv abstract page with architecture description, re-read by D11; the open PDF was located by D14 but not read).
- Summary / network: three operator networks are composed. Two physics-informed DeepONets run in parallel and map the applied current curve (and solid diffusivity) to lithium-ion concentration in each electrode; a third maps their surface concentrations to terminal voltage. The physics-informed version extrapolates in time better than the data-driven one; the differentiable composite is used to estimate parameters from voltage measurements. No history mechanism identified.
- Task/data: data source not stated on the abstract page (a simulated single-particle-type model is implied).
- Surfaced by: D4; D11 (web query on DeepONet battery "state of charge" estimation).

**C14. Neural Operators for PDE Backstepping Control of First-Order Hyperbolic PIDE with Recycle and Delay**
- Link: https://arxiv.org/abs/2307.11436 ; DOI 10.1016/j.sysconle.2024.105714
- Authors: Jie Qi, Jing Zhang, Miroslav Krstic
- Peer reviewed: yes, Systems & Control Letters 2024. Access: abstract only.
- Summary: DeepONet approximates the backstepping gain-kernel operator for systems with state and input/output delays, with stability proofs. It learns coefficient-to-kernel maps, not a signal-history operator. Simulated/analytical.
- Surfaced by: D4.

**C15. Neural Operators for Predictor Feedback Control of Nonlinear Delay Systems**
- Link: https://arxiv.org/abs/2411.18964
- Authors: Luke Bhan, Peijia Qin, Miroslav Krstic, Yuanyuan Shi
- Peer reviewed: yes, Learning for Dynamics and Control 2025 (venue as recorded earlier; the arXiv HTML names no venue).
- Access: full text + code (https://github.com/lukebhan/NeuralOperatorPredictorFeedback/), main text and appendix read; upgraded in round three by D11 from abstract only.
- Summary: recasts the predictor in predictor-feedback control as an operator-learning problem; a neural operator trained offline replaces the implicit ODE solve. Four models are trained: FNO, DeepONet, FNO+GRU and DeepONet+GRU (the GRU hybrids follow Michałowska et al., P1). Negative result: "FNO outperforms the other approaches as the DeepONet methods struggle with training stabilization", and the GRU extension did not improve results and led to overfitting.
- Network: parameter counts FNO 594,378; DeepONet 1,641,123; FNO+GRU 158,324; DeepONet+GRU 1,756,205. Branch and trunk layer details and the placement of the GRU are not given in the text.
- Inputs: the current state X(t) and the control history over the delay window, {U(t+theta), theta in [-D, 0)}. Delay D = 0.5 s and data step 0.1 s in the main experiment (a handful of history samples per channel; the count is not stated).
- Outputs: the predictor profile on [-D, 0]; its end value feeds the nominal control law.
- Task/data: stabilisation / tracking; simulated 5-link manipulator (about 250,000 samples from 2,660 trajectories). Test L2 error: FNO 1.53e-4, DeepONet 4.16e-4, FNO+GRU 3.02e-4, DeepONet+GRU 3.26e-4. All 25 closed-loop test trajectories were stabilised by every model.
- Surfaced by: D4; D11 (web query: neural operators predictor feedback delay DeepONet Krstic history input).

**C16. A Multifidelity deep operator network approach to closure for multiscale systems**
- Link: https://arxiv.org/abs/2303.08893 ; DOI 10.1016/j.cma.2023.116161
- Authors: Shady E. Ahmed, Panos Stinis
- Peer reviewed: yes, CMAME 2023. Access: abstract only.
- Summary: multifidelity DeepONet closure inside a reduced-order time integrator with "in-the-loop" training for stability. A search summary attributes a Mori-Zwanzig-like time-memory remark to the paper; not confirmed in full text. Simulated.
- Surfaced by: D3, D4.

**C17. Depth Operator Identification and Low-Rank Dynamic Pattern Mining of Time-Varying Hysteresis Effect of Thermal Inertia in Heating System Under Variable Working Conditions**
- Link: https://ieeexplore.ieee.org/document/11689620 ; https://doi.org/10.1109/icepae71371.2026.11689620
- Authors: Jianming Li, Zhizhong Shen, Qi Zhang, Chuang Xu, Yue Zhao (the Xplore text read by D16 truncated the names after "Yue"; "Yue Zhao" is from the earlier D9 record)
- Peer reviewed: yes (conference), 2026 7th International Conference (ICEPAE), IEEE; dates not read.
- Access: full text (IEEE Xplore HTML, all of sections II-IV), upgraded in round four by D16 from abstract only. Tables II and III were read by D18 from screenshots of the table images (could contain misread digits); Table I only partly legible. Code: not found.
- Summary: a DeepONet whose trunk (translated as "backbone network") also outputs a time-varying delay tau(t), so that the trunk basis is evaluated at the shifted time t - tau(t). The identified delay is appended to the response matrix, factorised by non-negative matrix factorisation, and the time-activation coefficients are concatenated with the raw input in a load-forecasting model. A distinct way of handling lagged response: **a learned time shift inside the trunk argument**. The paper is short and gives almost no implementation detail; evidence quality is low (no sizes, no ablation of the delay term) ([IEEE Xplore](https://ieeexplore.ieee.org/document/11689620)).
- Network: branch on m samples of the historical input function in a time window -> b in R^p; trunk on output time t -> p basis values plus "an additional time offset tau(t)"; prediction Phi[u](t) = sum_k b_k phi_k(t - tau(t)) + a_0 ("a learnable time transformation layer"). The motivating model is s(t) approx H[u(t - tau(t))]. Layer sizes, m and p: not found.
- Inputs: "historical input sequence" u(t) on [0, T] (heat-source dispatch command / load; exact variables not stated) in the branch; time coordinate in the trunk.
- Outputs: response s(t) and delay tau(t); downstream, a load forecast at horizons of 1 to 23 hours and a corrected heat-source command.
- Task/data: delay identification and heat-load forecasting (not electric load); real plant data ("from the database of a power plant in Suzhou"), 1-minute resolution: training 2020-01-01 to 2023-12-31 (2,102,400 samples), validation 2024 (525,600), test 2025-01-01 to 2025-06-30 (260,640), split into four operating modes. Identified average lags (Table I, partly legible): about 5-10 min (load-up), 15-25 min (load-reduction), 30-45 min (steady low load); none printed for the low-temperature-disturbance mode.
- Results (Table III, load-forecast MAPE in %, proposed / feature-selection hybrid neural network / improved equivalent-input-disturbance observer, read from an image): 1 h 1.42 / 2.08 / 3.15; 5 h 2.23 / 3.12 / 4.78; 11 h 3.11 / 4.05 / 6.14; 17 h 3.74 / 4.67 / 7.03; 23 h 4.23 / 5.13 / 7.66; printed mean 2.99 / 3.96 / 5.99 (the twelve listed values of the proposed method average 3.08 by the D18 reader's arithmetic, not 2.99). No DeepONet-family, LSTM or Transformer baseline.
- Surfaced by: D9 (Q-OA1; load forecast, delay, hysteresis); D16 (browser pass, URL opened https://doi.org/10.1109/icepae71371.2026.11689620); D18 (table re-read).

**C18. Operator Learning for Robust Discovery of Fractional-Order Dynamical Systems from Noisy Data**
- Link: https://www.researchsquare.com/article/rs-10945908/latest.pdf (DOI 10.21203/rs.3.rs-10945908/v1)
- Authors: Yones Yousefpur Azar, Hossein Kheiri, Hamidreza Marasi
- Peer reviewed: no (Research Square preprint, posted 15 Sep 2026).
- Access: full text, read in part (an unread lead in the earlier report, D9; read in round three by D14). Code: not found.
- Summary: a DeepONet pre-trained on simulated trajectories with noisy inputs and exact fractional derivatives as targets acts as a fractional-derivative estimator (a memory-type, nonlocal-in-time operator); its output feeds ensemble SINDy. Compared with a finite-difference fractional derivative at 5% noise. Not a forecasting model.
- Network, inputs, outputs: architecture sizes and input window not captured; noisy trajectory -> fractional derivative.
- Task/data: system identification; simulated only.
- Surfaced by: D9 (lead); D14 (partial full text).

**C19. BubbleOKAN (two-step DeepONet / DeepOKAN for bubble dynamics)**
- Link: https://doi.org/10.1016/j.cma.2025.118667
- Authors: not recorded in the notes. Peer reviewed: yes, CMAME 2025 (per OpenAlex). Access: record-level description only (not examined further by D10).
- Summary: a two-step DeepONet / DeepOKAN mapping a pressure history to the bubble-radius response; a history-to-response surrogate of the same class as the other entries in this section. Network details, inputs, outputs and data: not found.
- Surfaced by: D10 (forward citers of the two DeepM&Mnet papers, filtered by temporal keywords).

**C20. Delay compensation of multi-input distinct delay nonlinear systems via neural operators**
- Link: https://arxiv.org/abs/2509.17131
- Authors: Filip Bajraktari, Luke Bhan, Miroslav Krstic, Yuanyuan Shi
- Peer reviewed: no (preprint, Sept 2025). Access: full text + code (https://github.com/FilipBajraktari/Multi-Input-Predictor-Feedback-Control).
- Summary: stability result for approximate predictors when several control inputs have different actuation delays. FNO (42,211 parameters) and DeepONet (1,124,824) are both trained; branch/trunk details not given.
- Inputs: each predictor operator takes the current state (or the previous predictor's output), the control histories of the remaining inputs and the delay difference; histories are shifted and rescaled onto the unit interval so one operator can be reused without retraining.
- Outputs: predicted state trajectory on [0, 1], read at s = 1.
- Task/data: simulated unicycle (the abstract's "mobile robot experiment" is a simulation); 200,000 input-output pairs. Validation L2 0.25e-6 (FNO) versus 2.46e-6 (DeepONet); closed-loop trajectory error 5.144 (FNO), 4.874 (DeepONet), 5.131 (fixed-point iteration).
- Surfaced by: D11 (related-work chain from C15).

**C21. Delay-adaptive Control of Nonlinear Systems with Approximate Neural Operator Predictors**
- Link: https://arxiv.org/abs/2508.20367
- Authors: Luke Bhan, Miroslav Krstic, Yuanyuan Shi
- Peer reviewed: no (preprint, Aug 2025). Access: full text + code (https://github.com/lukebhan/Neural-Operator-Delay-Adaptive-Predictor-Feedback).
- Summary: predictor feedback for an unknown constant actuator delay; the predictor receives a delay estimate that is adapted online. FNO and DeepONet "performed similarly, but the speedup of DeepONet was larger"; layer details not given.
- Inputs -> outputs: current state, input history along the delay line (rescaled to [0, 1]) and the delay estimate -> predictor profile, read at s = 1.
- Task/data: simulated two-protein activator/repressor system. DeepONet speed-up 3.22x / 5.61x / 15.01x at grid steps 0.01 / 0.005 / 0.001.
- Surfaced by: D11 (same chain as C20).

**C22. Neural stochastic Volterra equations: learning path-dependent dynamics** (DeepONet as baseline on Volterra-type memory dynamics)
- Link: https://arxiv.org/abs/2407.19557 ; journal DOI https://doi.org/10.4208/jml.240926
- Authors: Martin Bergerhausen, David J. Prömel, David Scheffels
- Peer reviewed: yes per the OpenAlex record (Journal of Machine Learning, Dec 2025). Access: full text + code (https://github.com/davidscheffels/Neural_SVEs).
- Summary: not a DeepONet variant: it introduces neural stochastic Volterra equations with learned convolution kernels and benchmarks them against DeepONet and neural SDEs. It is the only source found that tests a DeepONet on Volterra-type memory dynamics. Negative result: DeepONet fits the training set but generalises far worse with few paths.
- Network (DeepONet baseline): feed-forward branch (a function on [0, T] on a fixed grid) and feed-forward trunk (evaluation time); sizes not reported.
- Inputs -> outputs: T = 5 with step 0.1 (about 51 grid points, inferred); which function enters the branch is not stated explicitly (the driving Brownian path is the natural reading); the initial condition is fixed because "DeepONet cannot handle random initial conditions" -> solution path on the grid.
- Task/data: simulated. Mean relative L2, train / test: disturbed pendulum with 100 paths, neural SVE 0.010 / 0.013 versus DeepONet 0.003 / 0.2; with 2,000 paths 0.006 / 0.006 versus 0.003 / 0.02; rough Heston with 100 paths 0.003 / 0.003 versus 0.035 / 0.13.
- Surfaced by: D11 (web query: DeepONet Volterra integral equation memory operator learning; OpenAlex delay/Volterra query).

**C23. Assessment of DeepONet for reliability analysis of stochastic nonlinear dynamical systems** (journal version cited as "Assessment of DeepONet for time-dependent reliability analysis of dynamical systems subjected to stochastic loading")
- Link: https://arxiv.org/abs/2201.13145 ; journal https://doi.org/10.1016/j.engstruct.2022.114811
- Authors: Shailesh Garg, Harshit Gupta, Souvik Chakraborty
- Peer reviewed: journal version yes (Engineering Structures 2022); the arXiv version was read. Access: full text (ar5iv). Code: none.
- Summary: a plain DeepONet maps a stochastic forcing history to the displacement response and is then used for first-passage failure probability. Memory (Bouc-Wen hysteresis state) is not represented explicitly; the full excitation from t = 0 is the input.
- Network: unstacked DeepONet; branch 100 -> BatchNorm -> 40 -> 40; trunk 1 -> BatchNorm -> 40 -> 40; ReLU; dot product.
- Inputs -> outputs: forcing at 100 points (100 Hz for 2 s) in the branch; a single query time in the trunk -> displacement at the query time.
- Task/data: simulated (Bouc-Wen oscillator, 5-DOF system, 76-DOF benchmark building; 25 to 1,500 training samples). A search summary claimed an RNN comparison in the journal version; the arXiv version read contains none.
- Surfaced by: D11 (web query on ESN-DeepONet; Crossref reference list of the ESN-DeepONet paper).

**C24. Compositional Power System Dynamic Model Using Causality-Aware Physics-Informed DeepONet**
- Link: https://openreview.net/forum?id=4WsNqMTkkb
- Authors: Zongqi Hu, Bai Cui
- Peer reviewed: workshop poster ("AI4PowerGrids 2026 Poster"). Access: abstract only.
- Summary: a physics-informed DeepONet "with causality" is trained as a component surrogate for synchronous generators (terminal-voltage trajectory -> current trajectory) and composed with the network equations through an optimisation problem. MAE of current magnitude 3.00e-2 p.u. with the true voltage trajectory and 5.32e-2 p.u. without. The causality mechanism is not described in the abstract.
- Inputs -> outputs: terminal-voltage time series -> generator current trajectory over the full horizon.
- Task/data: simulated (IEEE 39-bus).
- Surfaced by: D12 (OpenReview API term "deeponet").

**C25. A Case Study on Vibration Analysis using DeepONet**
- Link: https://openreview.net/forum?id=rbZb8VFo0n ; https://doi.org/10.58286/29877
- Authors: Eddie Liu, Saeid Hedayatrasa, Yunpeng Zhu, Liangliang Cheng
- Peer reviewed: conference paper, 11th European Workshop on Structural Health Monitoring (e-Journal of Nondestructive Testing 2024). Access: abstract only.
- Summary: "a preliminary numerical study on vibration analysis using DeepOnet": loading history -> vibration response under various loading scenarios; vanilla DeepONet; simulated. D12's abstract read describes a single-degree-of-freedom system; D11's record of the same DOI mentions an Euler beam (the notes differ).
- Surfaced by: D11 (OpenAlex sensor query, lead), D12 (OpenReview API term "deeponet").

**C26. Physics-informed operator learning for solving ODE/PDEs with time-dependent forcing term**
- Link: https://pergamos.lib.uoa.gr/uoa/dl/object/3331536/file.pdf
- Authors: Ioannis-Christos Kandias
- Peer reviewed: no. MSc thesis, National and Kapodistrian University of Athens, July 2024. Access: full text (first chapters and table of contents read).
- Summary: evaluates DeepONet and a physics-informed variant trained without paired data on a forced oscillator and a lithium-ion battery PDE. "Training with higher frequency inputs and using a hybrid approach (combining data and physics) boosts the accuracy and generalizability of the system to lower frequency inputs".
- Network: vanilla DeepONet (element-wise product plus bias); optional sinusoidal first layer in the trunk.
- Inputs -> outputs: the time-dependent forcing sampled at 100 equispaced sensors into the branch; time / coordinates into the trunk -> system response at the queried time.
- Task/data: simulated.
- Surfaced by: D12 (web search over thesis repositories).

**C27. Probabilistic Predictions of Process-Induced Deformation in Carbon/Epoxy Composites Using a Deep Operator Network**
- Link: https://arxiv.org/abs/2512.13746
- Authors: Elham Kiyani, Amit Makarand Deshpande, Madhura Limaye, Zhiwei Gao, Zongren Zou, Sai Aditya Pradeep, Srikanth Pilla, Gang Li, Zhen Li, George Em Karniadakis
- Peer reviewed: no (preprint, Dec 2025; v5 May 2026). Access: full text (first 100k characters); no code.
- Summary: a FiLM-conditioned DeepONet maps a cure-cycle temperature profile (a process history) to time histories of degree of cure, viscosity and deformation. Simulation-trained weights are transferred to scarce experiments by fine-tuning only the last branch layer on measured final deformation; uncertainty from deep ensembles and Ensemble Kalman Inversion.
- Network: branch = 3 hidden layers x 20 with FiLM (affine modulation by the initial degree of cure) on each hidden layer, output split into three latent vectors; trunk = 3 x 20 tanh; three dot products with a shared trunk basis.
- Inputs -> outputs: sampled temperature-time profile plus initial degree of cure in the branch; time in the trunk -> degree of cure, log-viscosity and deformation over time.
- Task/data: simulated (ABAQUS/COMPRO) for training; real experimental laminates (a handful of specimens, final deformation only) for transfer learning and validation; under 10% error against measured final deformation.
- Surfaced by: D15 (arXiv API all:deeponet and related queries).

**C28. Approximate Dynamic Optimization via Deep Neural Operators**
- Link: https://arxiv.org/abs/2607.03861
- Authors: Amin Nassaji, Ilias Mitrai, Prodromos Daoutidis
- Peer reviewed: yes per the arXiv comment (American Control Conference 2026). Access: full text; no code.
- Summary: DeepONets as amortised solvers of trajectory-optimisation problems: a desired output trajectory goes in, the optimal input trajectory comes out. A Fourier-feature trunk gives the lowest MAE in every setting (0.081 versus 0.150 for plain DeepONet and 0.102 for an FNN at 80% training data).
- Network: branch MLP on a specification vector, trunk MLP on normalised time (optionally with sin/cos features), dot product. Sizes not stated.
- Inputs -> outputs: sampled target profiles on a uniform time grid plus final conversion in the branch; normalised time in the trunk -> optimal reactor temperature profile.
- Task/data: optimal control; simulated.
- Surfaced by: D15 (arXiv API all:deeponet).

### 4. History window and lag inputs, including history in the trunk

See also: A5 and M3 (snapshot windows), R6-R8 (windows through recurrent branches), F3-F6 (lookback windows on real data), U1 (observed trajectory segment in the branch), T20 (PMNO queue of k = 5 states), T16 (two time levels per quantity), L1 (80 latent frames as channels), A16 and A3 (measured sequence on the trunk side).

**H1. Common Task Framework For a Critical Evaluation of Scientific Machine Learning Algorithms (lag-k DeepONet configuration)**
- Link: https://arxiv.org/abs/2510.23166
- Authors: Wyder, Goldfeder, Yermakov, Zhao, Riva, Williams, Zoro, Rude, Tomasetto, Germany, Bakarji, Maierhofer, Cranmer, Kutz
- Peer reviewed: yes, NeurIPS 2025 Datasets & Benchmarks. Access: full text + code (https://github.com/CTF-for-Science/ctf4science).
- Summary: benchmarks 13 methods on Lorenz and Kuramoto-Sivashinsky forecasting/reconstruction. Its DeepONet forecaster is autoregressive with a lag k of past states in the branch. DeepONet scores 57.80 on Lorenz (2nd of 13, behind LSTM 64.54) but 6.99 on KS (4th), with several long-horizon/noisy scores near or below zero; the authors remark operator learners were designed for smooth function-to-function problems rather than time stepping.
- Network: DeepXDE DeepONet; branch gets u_{t-1}..u_{t-k} (lag searched over 11-9999); trunk gets the spatial coordinate augmented with the time step.
- Inputs -> outputs: lag window of past states -> next state, rolled out.
- Task/data: forecasting benchmark; simulated.
- Surfaced by: D7 (survey/benchmark sweep); unread lead in D2.

**H2. The Seismic Wavefield Common Task Framework**
- Link: https://arxiv.org/abs/2512.19927
- Authors: Yermakov, Zhao, Denolle, Ni, Wyder, et al., Kutz
- Peer reviewed: preprint (D7); D3 records "ICLR per Semantic Scholar (unconfirmed)". Access: full text (partial) in D3; abstract only in D7; framework code as H1.
- Summary: same design on seismic wavefields. A search snippet says a lag parameter sets the length of past state history fed to the DeepONet branch; the DeepONet appendix itself was not read. The DeepONet forecaster scored poorly (average about -50 and -45; -100 on noise-free forecasting tasks) on simulated wavefields and on real distributed-acoustic-sensing data.
- Task/data: forecasting benchmark; simulated + real DAS recordings.
- Surfaced by: D3, D7; unconfirmed in D4.

**H3. Operator Learning with Branch-Trunk Factorization for Macroscopic Short-Term Speed Forecasting**
- Link: https://www.mdpi.com/2306-5729/10/12/207 (DOI 10.3390/data10120207)
- Authors: Bin Yu, Yong Chen, Dawei Luo, Joonsoo Bae
- Peer reviewed: yes, Data (MDPI) 10(12):207, 2025. Access: full text; code said to be at the paper's ref [45], URL not recovered.
- Summary: a plain DeepONet for next-step traffic speed with lagged speeds in the branch and contemporaneous covariates (not coordinates) in the trunk. Roughly tied with strong sequence baselines.
- Network: branch MLP 2 x 256, ReLU, dropout 0.1 -> p = 128; trunk MLP of the same shape; inner product.
- Inputs -> outputs: 12 lagged speeds (flattened); 6 covariates of the target edge at time t (density, occupancy, entered, left, waiting time, travel time); trunk gets no lead time or location -> scalar next-step speed. The paper has internal inconsistencies in stated input dimensions.
- Task/data: forecasting; simulated SUMO (about 1.19M samples) + real METR-LA (207 detectors, 5-min). R2 on METR-LA: DeepONet 0.9172, Transformer 0.9137, GNN 0.8952, MLP 0.8791; on SUMO: LSTM 0.8188, Transformer 0.8152, DeepONet 0.8122. Adding spatial neighbour features reduced performance.
- Surfaced by: D5 (query "DeepONet traffic flow prediction"), D7; unread lead in D1.

**H4. DeepVIVONet: Using deep neural operators to optimize sensor locations with application to vortex-induced vibrations**
- Link: https://arxiv.org/abs/2501.04105
- Authors: Ruyin Wan, Ehsan Kharazmi, Michael S. Triantafyllou, George Em Karniadakis
- Peer reviewed: not found (preprint, Jan 2025). Access: full text; code not found.
- Summary: reconstructs and forecasts riser strain from sparse sensors; for forecasting, the branch gets a stack of past sensor readings over a look-back window.
- Network: FC branch and trunk, 6 hidden layers x 50; sum of products + bias.
- Inputs -> outputs: strain readings from 3 observer sensors stacked over a look-back window ending at step j-1 (length not stated); the trunk takes the target location (D3: time and location) -> strain at arbitrary location for current and future steps.
- Task/data: reconstruction + forecasting; real (Norwegian Deepwater Programme riser VIV tests, 40 sensors, 1200 Hz). Forecast results qualitative.
- Surfaced by: D3 (WebSearch real-data query), D4 (VIV / bridge aerodynamics query).

**H5. Predicting Time-Dependent Flow Over Complex Geometries Using Operator Networks**
- Link: https://arxiv.org/abs/2512.04434 ; DOI 10.1016/j.cma.2026.118931
- Authors: Ali Rabeh, Suresh Murugaiyan, Adarsh Krishnamurthy, Baskar Ganapathysubramanian
- Peer reviewed: yes, CMAME 456 (2026) 118931. Access: full text + code (https://github.com/baskargroup/TimeDependent-DeepONet).
- Summary: geometry-aware DeepONet with a CNN branch over stacked past velocity frames and a signed-distance-field trunk. About 5% single-step error, but autoregressive rollout drifts to about 55% by step 60; longer input histories only delayed error growth by a few steps.
- Network: branch = three parallel conv streams (1x1, 3x3, 5x5) -> 3-layer MLP; trunk = 3-layer MLP on (x, y, SDF); element-wise product then dot product; about 1.6M parameters.
- Inputs -> outputs: s past velocity frames channel-stacked (main experiments s = 1; s = 4, 8, 16 tested) -> next-step (u, v) field.
- Task/data: flow surrogate; simulated FlowBench (841 train / 262 test geometries).
- Surfaced by: D3 (arXiv API; citations of TI-DeepONet), D7.

**H6. DeepGraphONet: A Deep Graph Operator Network to Learn and Zero-shot Transfer the Dynamic Response of Networked Systems**
- Link: https://arxiv.org/abs/2209.10622
- Authors: Yixuan Sun, Christian Moya, Guang Lin, Meng Yue
- Peer reviewed: D3, D4, D5: not found; D8: IEEE Systems Journal 2023 (OpenAlex). Access: full text + code link (https://github.com/cmoyacal/graph-deepOnet, "public upon acceptance") in D3; abstract only in D4 and D5.
- Summary: a GNN branch reads a finite history of graph states; the trunk reads the query time within a prediction horizon; the trained model transfers zero-shot to larger sub-graphs. The rollout re-feeds newly observed ground truth, so error accumulation is not addressed.
- Network: branch = 20 GraphSAGE-style layers giving 100 coefficients per node; trunk = 5-layer MLP giving 100 basis functions; per-node dot product.
- Inputs -> outputs: graph-state history over a memory window (50/100/200 ms power grid; 60 min traffic) stacked per node as channels; a resolution-independent variant feeds a random half of the samples with their time stamps; trunk = h in [0, h_max] -> every node's state at t + h.
- Task/data: forecasting; simulated power grid (16-generator, 68-bus) and real traffic (METR-LA; 10.79% error at 1 h when transferred from 20 to 179 nodes). D4 and D5, at abstract level, could not confirm the traffic data are real.
- Surfaced by: D3 (arXiv API), D4, D5 (power-grid query); D8 seed.

**H7. Deep neural operators can predict the real-time response of floating offshore structures under irregular waves ("DeepONet with history")**
- Link: https://arxiv.org/abs/2302.06667
- Authors: Qianying Cao, Somdatta Goswami, Tapas Tripura, Souvik Chakraborty, George Em Karniadakis
- Peer reviewed: D4: Computers & Structures vol. 291, 2024 (per an OSTI record); D3, D5, D7: venue not found.
- Access: full text + code (https://github.com/qianyingcao/Deep-neural-operators-for-the-response-of-floating-offshore-structures).
- Summary: compares DeepONet, FNO, WNO and a GRU. In "DeepONet with history" the n_h = 5 most recent response values enter the trunk with the time coordinate, and at inference the model's own outputs are fed back. For surge motion vanilla operators fail and the history variant is best; accuracy improves with more history terms.
- Network: FC branch/trunk (e.g. [100,100,300]); dot product; optional second branch for 6 initial conditions.
- Inputs -> outputs: wave elevation over 200 s at 0.2 s (1000 points) in the branch; time + 5 past responses in the trunk -> heave, pitch, surge, mooring tension.
- Task/data: response prediction; simulated (OrcaFlex) despite "real-time" in the title; the paper states no experimental or field data were considered.
- Surfaced by: D3, D4, D5 (wave forecasting query), D7.

**H8. Forecasting solar-thermal systems performance under transient operation using a data-driven machine learning approach based on the deep operator network architecture**
- Link: https://doi.org/10.1016/j.enconman.2021.115063 ; https://www.osti.gov/biblio/1839596
- Authors: Julian D. Osorio, Zhicheng Wang, George Em Karniadakis, Shengze Cai, Chryssostomos Chryssostomidis, Mayank Panwar, Rob Hovsapian
- Peer reviewed: yes, Energy Conversion and Management 252, 2021/2022. Access: abstract only (OSTI) in D8; title-only record in D9. Re-opened in round four by D16: the OSTI page holds the abstract, metadata and reference list only, with no full-text link; the only addition is the report number NREL/JA-5700-80728.
- Summary: an early DeepONet forecaster with a "modified" architecture in which historical data of the predicted quantity replaces the time coordinate in the trunk. With sparse 20-minute data the DeepONet keeps state-of-charge deviation below 2.0% for about 3.5 days versus 14 hours for an LSTM.
- Network: branch = driving input functions; trunk = history of the output quantity. Layer types and fusion: not found.
- Inputs -> outputs: solar irradiance, air temperature and load profiles; past values of the predicted quantity -> state of charge and efficiency up to seven days ahead.
- Task/data: forecasting; simulated targets from a physics-based system model, with real solar irradiance as driver in one scenario.
- Surfaced by: D8 (Lu et al. citing list; forecast), D9 (Q-OA1; solar, forecast).

**H9. Reduced-order modeling of steam turbine rotor based on Hybrid-DeepONet architecture**
- Link: https://doi.org/10.1016/j.csite.2026.107949
- Authors: Jianjun Yan, Ziang Zhang, Xiaobing Cai, Hanghang Gu, Junwei Zhou
- Peer reviewed: yes, Case Studies in Thermal Engineering, 2026. Access: abstract only.
- Summary / network: role-swapped design: an LSTM-based trunk extracts temporal features and an MLP branch encodes physical parameters, with an adaptive time-masking mechanism driven by physical state variations. Fusion not stated.
- Inputs -> outputs: sliding-window segments of operating data (trunk); physical parameters (branch) -> rotor stress and temperature fields.
- Task/data: simulated (finite-element multiphysics).
- Surfaced by: D8, D9.

**H10. Real-time distortion prediction in metallic additive manufacturing via a physics-informed neural operator approach (PIDeepONet-RNN)**
- Link: https://arxiv.org/abs/2511.13178
- Authors: Mingxuan Tian, Haochen Mu, Donghong Ding, Mengjiao Li, Yuhan Ding, Jianping Zhao
- Peer reviewed: no (preprint).
- Access: full text (PDF converted to text), upgraded in round three by D14 from abstract only. Code: not found.
- Summary: a branch-trunk model in which both sub-networks are recurrent field encoders: the trunk consumes the temperature-field history and the branch the distortion-field history, and their feature maps are multiplied to forecast the distortion field 15 s ahead. A heat-conduction residual constrains the trunk. In the round-three full-text batch it is the only design where both sub-networks are recurrent.
- Network: branch and trunk each = "Spatiotemporal Encoder + ConvLSTM" (3D convolutions that downsample along time, then several ConvLSTM layers); outputs coupled "globally using a field-level Hadamard product" (not a coefficient inner product). Layer counts and channel widths not captured.
- Inputs: temperature history T_0..T_t into the trunk and distortion history U_0..U_t into the branch, as 2D field matrices sampled at 1 s; the number of history steps was not captured.
- Outputs: z- and y-direction distortion fields for the next 15 s (multi-step).
- Task/data: forecasting; simulated (ANSYS thermo-mechanical FEM of wire-arc thin walls, calibrated against thermal-camera and laser-scan experiments; 20 process cases, 6,880 samples; 16 structures train, 4 test). Baselines CNN, ST-ConvLSTM, DeepONet-RNN without physics. Average MAE 0.0298 mm (z) and 0.0157 mm (y); prediction 150 ms versus about 4 h for FEM.
- Surfaced by: D3 (arXiv API); D14 (full-text upgrade).

**H11. Physics-Informed Continual Learning of Inverse Problems in Power System Applications (C-PIDDONet / PIDDONet)** (new in round four)
- Link: https://ieeexplore.ieee.org/document/11800860 ; https://doi.org/10.1109/SmartGridComm69338.2026.11800860
- Authors: Longyun Liao, Jhelum Chakravorty, Nicolò Ripamonti, Nandinee Haq
- Peer reviewed: yes (conference). Venue inferred: the venue name is truncated in the search record ("2026 IEEE International Conference on Communicatio..."); the DOI prefix "SmartGridComm69338" indicates IEEE SmartGridComm 2026.
- Access: full text (IEEE Xplore HTML body, all four sections; equations and Tables I-VIII not read). Code: not found.
- Summary: two coupled DeepONets take a window of past observations and forecast (a) the following observations ("effect prediction") and (b) the hidden, time-varying system parameter ("cause prediction"); a physics-residual block ties the two outputs together through the governing ODE and is the main supervision for the parameter. The model is pretrained on synthetic parameter families and adapted online with "D-POLA", a three-state controller that learns a learning rate and skips retraining when it falls below a threshold. Of the three papers D19 added, it is the only one that forecasts ([IEEE Xplore](https://ieeexplore.ieee.org/document/11800860)).
- Network: "the branch net processes the input sequence to extract features from the discrete observations"; "the trunk net takes the time coordinate at a time step within the time window"; combined "through an inner product". Datasets 1 and 2: one branch = "three 1D convolutional layers (stride 2, kernel size 3, zero padding), followed by a linear projection to a 250-dimensional latent space from a 127-dimensional feature vector"; the other branch = "5-layer MultiLayer Perceptron (MLP, hidden size 40, output dimension 250)"; "Each trunk network is a 5-layer MLP (hidden size 40, output dimension 250) taking the scalar time coordinate as input". Dataset 3: "three branch networks and two trunk networks within a multi-output DeepONet framework" (branches 5-layer MLPs, hidden 1000, output 500; trunks 3-layer MLPs, hidden 20, output 500). Which quantity gets the CNN branch: not found. No recurrent or attention component.
- Inputs: "Both branch networks take as input a 1024-dimensional vector of historical states" (lookback = 1024 samples). Step sizes per dataset: not found (values lost in extraction). Trunk: scalar time; "to obtain the output forecast sequence of observations, the trunk net takes a sequence of time coordinates as input".
- Outputs: the forecast sequence of observations for the subsequent steps and the forecast sequence of system parameters (direct multi-step through trunk queries). Horizon: not found.
- Task/data: forecasting and parameter estimation; simulated only ("state trajectories are then generated numerically using Runge-Kutta"): transformer insulation-paper degradation, a grid-following converter providing synthetic inertia, and a heat exchanger with two control volumes. Baselines: an inverse PINN with and without online adaptation, plus ablations. Results: the text says "C-PIDDONet outperforms the baselines in all tasks" and that fine-tuning "takes less than 1 hour, which is 6.25% of the pretraining time"; all relative-L2 numbers are in image tables (not read).
- Caveats (D19 reader): no LSTM, Transformer or plain-DeepONet baseline; ground-truth parameters exist only because the data are synthetic.
- Surfaced by: D19 (IEEE Xplore full-text search B, rank 393 of 514; also in B AND "time series", B AND forecasting, B AND "remaining useful life", B AND historical). The title contains neither "DeepONet" nor "operator".

### 5. Multiple-input and exogenous-input branches

See also: V1 (state branch + history branch + step-size trunk), L3 (MITONet: state, boundary series and parameter branches), R6 (per-station branches versus one shared branch), A15 (attention-fused branches), T16 (four branch sub-networks), F3 (forcing, static features and simulated flow concatenated in one branch).

**M1. MIONet: Learning multiple-input operators via tensor product**
- Link: https://arxiv.org/abs/2202.06137
- Authors: Pengzhan Jin, Shuai Meng, Lu Lu
- Peer reviewed: yes, SIAM Journal on Scientific Computing, 2022 (OSTI record; D8 OpenAlex). Access: abstract only. Code [background, not re-verified]: https://github.com/lu-group/mionet
- Summary: extends DeepONet to operators with several input functions, with a universal approximation theorem; reduces to DeepONet for one input.
- Network: one branch per input function + one trunk. Merge [background, not re-verified; consistent with the title and with V1's verified formula]: element-wise product of all branch outputs and the trunk output, summed over p.
- Inputs -> outputs: each input function at its own sensors -> output function at the trunk query.
- Task/data: ODE/PDE surrogates; simulated. A GNOT search snippet notes a MIONet baseline must pad variable-length inputs to a common maximum.
- Surfaced by: D6 (query "MIONet multiple-input operator network Jin Meng Lu arXiv"); D8 seed (396 citing works).

**M2. Fourier-MIONet: Fourier-enhanced multiple-input neural operators for multiphase modeling of geological carbon sequestration**
- Link: https://arxiv.org/abs/2303.04778 ; DOI 10.1016/j.ress.2024.110392
- Authors: D6 lists Zhongyi Jiang, Min Zhu, Dongzhuo Li, Qiuzi Li, Yanhua O. Yuan, Lu Lu; D8's OpenAlex record lists Zhongyi Jiang, Min Zhu, Lu Lu (notes conflict).
- Peer reviewed: yes, Reliability Engineering & System Safety 251, 2024. Access: abstract only.
- Summary: MIONet combined with FNO layers; 90% fewer parameters and about 3.5x faster training than U-FNO.
- Network [background, not re-verified]: branches for field inputs and scalar parameters, a time-only trunk, element-wise product, then Fourier/U-FNO decoding. TNO's related work classes it as an autoregressive (L = 1) temporal DeepONet; the original was not opened to check this.
- Task/data: surrogate; simulated.
- Surfaced by: D6; named in D7; D8 confirmation.

**M3. Temporal Neural Operator for Modeling Time-Dependent Physical Phenomena (TNO)**
- Link: https://arxiv.org/abs/2504.20249 ; DOI 10.1038/s41598-025-16922-5
- Authors: Waleed Diab, Mohammed Al Kobaisi
- Peer reviewed: yes, Scientific Reports 2025 (D2, D3 via Semantic Scholar, D6/D7 via the TU Delft repository, D8 OpenAlex). D4 recorded "not found (preprint)".
- Access: full text (arXiv v1 HTML) in D2, D3, D4, D6, D7; code "available upon request" (no repo).
- Summary: adds a dedicated temporal branch (t-branch) that encodes the solution history, next to the ordinary branch (auxiliary input fields) and the trunk (space-time coordinates). Trained with a Markov assumption, teacher forcing followed by fine-tuning on its own predictions, and temporal bundling of K future steps. Removing the t-branch roughly doubles RMSE/MAE; replacing the U-Net by an MLP significantly worsens spatial error. The authors warn that predicting all steps at once erodes extrapolation.
- Network: branch and t-branch each = linear encoder to p channels -> adaptive average pooling -> U-Net -> bilinear upsampling; trunk = tanh FNN on (t, x) giving p x H x W; Hadamard product of the three; shared pointwise MLP decoding to K steps. No temporal positional encoding. 0.12M to 39.4M parameters.
- Inputs -> outputs: L past solution snapshots into the t-branch (L = 1 Europe and CO2; L = 365 global); forcing/coefficient fields and scalars into the branch; (t, x) grid into the trunk -> K future fields (K = 4, 365, 3), rolled out.
- Task/data: forecasting; real observational/reanalysis data (E-OBS European daily temperature, trained at 0.25 degree and tested on future data at 0.1 degree; NCEP/NCAR Reanalysis 1) plus the simulated U-FNO CO2 dataset. European MAE 2.68 C (2.83 C on the unseen grid), lowest error at all lead times versus one-step/multi-step DeepONet and Fourier-DeepONet; five-year global extrapolation (relative L2 0.016); CO2 trained to 1.8 years and tested to 30 years. No independent replication found.
- Surfaced by: D1 (noted, out of direction), D2 (query "temporal convolutional network DeepONet branch TCN"), D3 (arXiv API; real-data WebSearch), D4 (query "DeepONet time series forecasting real-world data history window branch"), D6 (via TI-DeepONet citing it), D7 (query "temporal neural operator TNO DeepONet arXiv"); unverified lead in D5; D8 seed.

**M4. TNO precursors and follow-ups (three EAGE conference papers; abstracts only)**
- "Temporal Extrapolation and Reliable Generalization via 2U-Nets Deep Operator Network (2U-DeepONet) for Time-Dependent PDEs", ECMOR 2024, https://doi.org/10.3997/2214-4609.202437052: learns the time-evolution operator and extrapolates beyond the temporal training horizon.
- "Temporal Extrapolation and Reliable Generalization via Temporal Neural Operator (TNO) for Geologic Carbon Storage", EAGE 2025, https://doi.org/10.3997/2214-4609.2025638027: "leverages the U-DeepONet architecture along with an additional U-Net path to process initial conditions"; temporal bundling.
- "Comparative study on Neural Operators for Reservoir Simulation", Waleed Diab, Tsubasa Onishi, A.A. Turki, Mohammed Al Kobaisi, ECMOR 2026, https://doi.org/10.3997/2214-4609.202637052: first part of abstract only.
- Authors (first two): Diab and Al Kobaisi. Peer reviewed: conference papers. Network details, inputs and outputs beyond the above: not found. Data: simulated reservoir data.
- Surfaced by: D8 (Lu et al., TNO and MIONet citing lists; autoregressive, temporal), D9 (temporal bundling keyword).

**M5. Single vs. Multiple Branches in DeepONet and S-DeepONet: Network Architecture Follows Coupling in Multiphysics Systems** (v1 title: "When Network Architecture Meets Physics: Deep Operator Learning for Coupled Multiphysics")
- Link: https://arxiv.org/abs/2507.03660
- Authors: Jaewan Park, Kazuma Kobayashi, Qibang Liu, Seid Koric, Diab Abueidda, Syed Bahauddin Alam
- Peer reviewed: no journal reference (preprint; v2 June 2026). Access: full text + code (https://github.com/benjamin0303/Single_vs_Multiple_Branches_in_S_DeepONet; data on Hugging Face) in D1 and D7; abstract only in D6.
- Summary: asks whether two time-dependent input histories should share one GRU branch or get one branch each (MIONet-style Hadamard merge). A single branch wins when the physics is tightly coupled (temperature relative L2 0.53% versus 3.81%; potential 0.76% versus 4.23%); two branches are slightly better when decoupled (0.070% versus 0.081%). A search snippet adds that the two-branch design is more sensitive to measurement noise.
- Network: GRU encoder-decoder branch, hidden dimension 100; two-branch outputs multiplied element-wise, then dot product with the trunk; about 0.8M versus 1.5M parameters. The paper is internally inconsistent on the electro-thermal trunk input.
- Inputs -> outputs: two histories at 101 steps (shape [101, 2] for the single branch) -> two fields at the final time step.
- Task/data: surrogate; simulated (FEniCSx 5,000; Abaqus 5,494 and 3,000).
- Surfaced by: D1, D6, D7.

**M6. Physics-informed Multiple-Input Operators for efficient dynamic response prediction of structures**
- Link: https://arxiv.org/abs/2505.07090
- Authors: Bilal Ahmed, Yuqing Qiu, Diab W. Abueidda, Waleed El-Sekelly, Tarek Abdoun, Mostafa E. Mobasher
- Peer reviewed: no (preprint, May 2025). Access: full text (D1); abstract only (D6). Code not found.
- Summary: a non-recurrent MIONet with a second, temporal trunk as an alternative to a GRU-branch DeepONet, which it argues is tied to fixed time steps. The GRU-DeepONet is slightly more accurate pointwise but needs about 50 minutes of training versus about 20; its output is fixed to 56 predefined steps.
- Network: baseline = GRU branch + spatial trunk (sizes not given); proposed = FNN branch [2, 200 x 5, 200], spatial trunk, temporal trunk [1, ..., 200], einsum merge + bias; physics-informed loss.
- Inputs -> outputs: load parameters (velocity, load) in the branch; node coordinates and time in two trunks -> response continuous in time.
- Task/data: structural dynamics surrogate; simulated (Abaqus); real KW-51 bridge monitoring data used only to validate FE natural frequencies.
- Surfaced by: D1, D6; search-summary context in D2; lead in D3.

**M7. Pi-DON: Physics-Informed Deep Operator Network for Control-Oriented Modeling of Thermal Systems in Cluster of Buildings**
- Link: https://doi.org/10.26868/25222708.2025.1818
- Authors: Muhammad Hafeez Saeed, Hussain Kazmi, Geert Deconinck
- Peer reviewed: yes, Building Simulation 2025 (IBPSA conference). Access: full text (D9); abstract only (D8). No code link.
- Summary / network: a common branch (ambient + solar) and building-specific branches (heat-pump signal + initial condition) aggregated by element-wise addition; two separate trunk nets (indoor and envelope temperature) take time. Physics loss = RC-model ODE residual.
- Inputs -> outputs: ambient temperature, solar irradiation and heat-pump signal each sampled at 100 points over a 24-h horizon, plus initial indoor temperature (future exogenous forcings over the horizon, not a past-lag window) -> 24-h trajectories of indoor and envelope temperature for three buildings.
- Task/data: simulated (RC model); baselines data-driven DeepONet and LSTM.
- Surfaced by: D8, D9.

**M8. D2NO: Efficient Handling of Heterogeneous Input Function Spaces with Distributed Deep Neural Operators**
- Link: https://arxiv.org/abs/2310.18888
- Authors: Zecheng Zhang, Christian Moya, Lu Lu, Guang Lin, Hayden Schaeffer
- Peer reviewed: yes, CMAME 428 (2024). Access: abstract only.
- Summary / network: partitions the input function space; each class of inputs (with its own sensors) gets an independent branch while one trunk is shared. Inputs -> outputs: heterogeneous input functions -> output function. Simulated.
- Surfaced by: D6.

**M9. Fed-DeepONet (federated DeepONet)**
- Link: https://www.mdpi.com/1999-4893/15/9/325
- Authors: Christian Moya, Guang Lin
- Peer reviewed: yes, Algorithms (MDPI) 15(9):325, 2022. Access: abstract only.
- Summary: clients train DeepONets collaboratively under a central server; requires the same number of sensors per client (limitation noted by D2NO). Does not relax the input format. Network, inputs, outputs: standard DeepONet (details not read).
- Surfaced by: D6.

**M10. Multifidelity DeepONets (two papers; abstracts only)**
- (a) "Multifidelity Deep Operator Networks For Data-Driven and Physics-Informed Problems", https://arxiv.org/abs/2204.09157, Amanda A. Howard, Mauro Perego, George Em Karniadakis, Panos Stinis; Journal of Computational Physics 2023. (b) "Multifidelity deep neural operators for efficient learning of partial differential equations...", https://arxiv.org/abs/2204.06684, Lu Lu, Raphael Pestourie, Steven G. Johnson, Giuseppe Romano; venue [background] Physical Review Research 2022, not verified.
- Summary / network: two DeepONets coupled by residual learning and input augmentation; the low-fidelity prediction is an additional input to the high-fidelity DeepONet. Task/data: surrogate; simulated.
- Surfaced by: D6.

**M11. Virtual sensing to enable real-time monitoring of inaccessible locations & unmeasurable parameters (MIMONet)**
- Link: https://www.nature.com/articles/s41467-026-77463-7 (DOI 10.1038/s41467-026-77463-7); open version read: https://arxiv.org/abs/2412.00107 (v3, 18 Aug 2026)
- Authors: Kazuma Kobayashi, Farid Ahmed, Jaewan Park, Subhankar Sarkar, Seid Koric, Souvik Chakraborty, Syed Bahauddin Alam
- Peer reviewed: yes, Nature Communications (2026); the arXiv v3 was read.
- Access: full text + code (https://github.com/kkazuma19/MIMONet; archived at https://doi.org/10.5281/zenodo.21224751), upgraded in round three by D14 from abstract only.
- Summary: a multi-input, multi-output branch-trunk operator that reconstructs coupled fields at inaccessible coordinates from sparse heterogeneous measurements. Branch latents are fused multiplicatively; one trunk decodes several output channels. It is a reconstruction model, not a forecaster.
- Network: modality-specific MLP branches (ReLU) fused by element-wise product, latent width 256; trunk MLP [2, 256, 256, 256, 256 x m] for m output channels; per-channel inner product plus bias. Lid-driven-cavity branch [90, 512, 512, 512, 256]; subchannel and heat-exchanger branches [100, 512, 512, 512, 256] and [2, 512, 512, 512, 256]. No recurrent or convolutional encoder. A nonlinear-decoder variant (MIMONet-NL) is used for the ocean case.
- Inputs: cavity: lid-velocity history sampled at 90 time levels, flattened into an MLP branch; trunk (x, y). Subchannel: 100-point axial heat-source profile + scalars. Heat exchanger: 100-point wall-flux profile + scalars. Ocean: 400 temperature measurements with Fourier-encoded coordinates in one branch, 400 salinity measurements in a second.
- Outputs: field values at query coordinates at a single time (e.g. p, |v|, k at the final time for the cavity).
- Task/data: virtual sensing. Simulated (ANSYS Fluent): cavity 4,937 pairs, subchannel 5,000, heat exchanger 1,546. Real: PEM fuel-cell current-density mapping (University of Seville), BSC/IEA-Wind Tall Tower dataset, and GLORYS12V1 ocean reanalysis (730 daily fields; an observation-constrained reanalysis). Channel-mean relative L2: cavity 3.3% (KCN 25.0%, NOMAD 41.9%, GeoFNO 68.0%); subchannel 2.2%; heat exchanger 0.95%. Abstract-level real-data claims: 84% lower error than the best classical baseline for the fuel-cell field from 10% sensor coverage, 83% for hub-height wind, 4.1x lower sea-surface-height error.
- Corrected in round three: a D7 search snippet had claimed a branch for time-dependent sensor histories. The full text shows the only history input is a 90-point vector flattened into an MLP branch; there is no sequence model.
- Surfaced by: D7 (unverified lead), D8 (confirmed by DOI), D14 (full-text upgrade via Unpaywall -> arXiv).

**M12. Physics-Informed Deep Operator Network Surrogate for Lithium-Ion Cell Dynamics**
- Link: https://ieeexplore.ieee.org/document/11544693 ; https://doi.org/10.1109/dcas69364.2026.11544693
- Authors: Rahmat Adesunkanmi, Yassine Hafiane, Adel Alaeddini, Mahesh Krishnamurthy
- Peer reviewed: yes (conference), 2026 IEEE 19th Dallas Circuits and Systems Conference (DCAS), 10-12 April 2026; added to Xplore 9 June 2026.
- Access: full text, partial (IEEE Xplore HTML; sections II, III, start of IV and the conclusion read; results section not read), upgraded in round four by D16 from abstract only. Code: not found.
- Summary: a DeepONet surrogate of the P2D (Doyle-Fuller-Newman) battery model. **Not a history-window model**: one branch encodes the whole sampled current profile (the full input function) together with ambient temperature and four cell parameters, and several field-specific trunks take space-time coordinates. Only terminal voltage and temperature are supervised; internal fields are constrained by PDE, boundary and initial residuals at collocation points ([IEEE Xplore](https://ieeexplore.ieee.org/document/11544693)).
- Network: y_hat(xi; d, T_amb, p) = sum_k b_k(d, T_amb, p) t_k(xi); "field-specific trunk networks encode the query coordinates, e.g., (x,t) for electrolyte and potential variables and (x,r,t) for solid concentration". The abstract calls it an "encoder-trunk architecture". Branch type (MLP or other) and sizes not stated in the part read. Heteroscedastic Gaussian head.
- Inputs: branch = current trajectory over the whole protocol (optionally piecewise constant), scalar ambient temperature, four cell parameters; trunks = (x,t) or (x,r,t).
- Outputs: voltage and lumped-temperature trajectories over [0, T_max], plus latent fields. One-shot over the whole protocol; not autoregressive.
- Task/data: surrogate; simulated (PyBaMM P2D with lumped thermal balance). Numbers not read. The conclusion states low voltage errors on held-out cells, while "for temperature, the surrogate captures the correct temporal trends ... but exhibits a systematic bias in absolute level".
- Surfaced by: D8, D9; D16 (browser pass, URL opened https://doi.org/10.1109/dcas69364.2026.11544693).

**M13. Real-Time Prediction of Gas Flow Dynamics in Diesel Engines using a Deep Neural Operator Framework**
- Link: https://arxiv.org/abs/2304.00567 ; read via https://ar5iv.labs.arxiv.org/html/2304.00567
- Authors: Varun Kumar, Somdatta Goswami, Daniel J. Smith, George Em Karniadakis
- Peer reviewed: Applied Intelligence (2023) per the arXiv page (not re-verified in round three).
- Access: full text, upgraded in round three by D14 from abstract only. Code: none; data on request with Cummins permission.
- Summary: a multi-branch, multi-trunk feed-forward DeepONet maps short windows of four measured engine inputs plus initial states to seven gas-path states, with optional window-to-window chaining of initial conditions.
- Network: 9 branch nets and 7 trunk nets, all feed-forward, width 128, depth 2-3, Swish, dropout 0-0.20. No RNN or CNN.
- Inputs: engine speed, fueling, EGR valve position and VGT valve position, each as windows of 10 time points described as a 5 s chunk (the text prints the sampling rate as "22 Hz", inconsistent with 10 points per 5 s); initial conditions of the measurable states; trunk = time points within the window.
- Outputs: seven states over each window; evaluated on a continuous 1000 s segment. In "sequence-to-sequence" mode the last predicted point becomes the next window's initial condition.
- Task/data: surrogate; inputs are real test-bed measurements from a heavy-duty engine (about 15 hours), targets are simulated with a Simulink mean-value model. Relative L2 (%): intake pressure 4.96, exhaust pressure 6.44, turbo speed 3.56; with chained initial conditions 11.54 / 12.64 / 11.17. No competing model.
- Corrected in round three: the earlier report classed the data as simulated. Inputs are measured and targets simulated (Real-in), and chaining windows roughly doubles the error.
- Surfaced by: D5; D14 (full-text upgrade via ar5iv).

**M14. A Graph-Enhanced DeepONet Approach for Real-Time Estimating Hydrogen-Enriched Natural Gas Flow**
- Link: https://arxiv.org/abs/2504.08816
- Authors: Sicheng Liu, Hongchang Huang, Bo Yang, Mingxuan Cai, Xu Yang, Xinping Guan
- Peer reviewed: no (preprint).
- Access: full text (short paper, about 10,800 characters), upgraded in round three by D14 from abstract only. Code: none.
- Summary / network: branch outputs aggregated through a graph neural network encoding pipeline topology; trunk takes pipeline index, relative position and time; dot product.
- Inputs -> outputs: partial initial conditions from S sensors at t = 0 and boundary-condition samples (K points); no measurement history -> flow state at the query.
- Task/data: dataset and numeric results are not given in the text.
- Surfaced by: D3; D14 (full-text upgrade).

**M15. Efficient and generalizable nested Fourier-DeepONet for three-dimensional geological carbon sequestration**
- Link: https://doi.org/10.1080/19942060.2024.2435457 ; open version read: https://arxiv.org/html/2409.16572
- Authors: Lee, Zhu, Xi, Wang, Yuan, Lu (surnames as in the notes)
- Peer reviewed: yes, Engineering Applications of Computational Fluid Mechanics, 2024.
- Access: full text + code (https://github.com/lu-group/nested-fourier-deeponet-gcs-3d); a confirmed-record lead in the earlier report, read in round three by D14.
- Summary: one Fourier-DeepONet per grid-refinement level; nesting is across resolution levels (each level also receives the coarser level's output), not across time.
- Network: branch takes permeability map, temperature, initial pressure and injection rates; trunk takes the time coordinate; pointwise multiplication, then four 3D Fourier layers and a projection.
- Inputs -> outputs: static fields and scalars in the branch; time in the trunk -> pressure and saturation at 24 snapshots up to 30 years. No history input.
- Task/data: surrogate; simulated (3,009 ECLIPSE simulations). Pressure error 0.565% versus 0.625% for a retrained nested FNO; time extrapolation (train to 15 years, test to 30) raises pressure error by under 1%.
- Corrected in round three: the earlier report relayed, from TNO's related work, a characterisation of this model as an "L = 1 autoregressive temporal DeepONet". In the text read, time is a trunk coordinate and the model is not autoregressive in time.
- Surfaced by: D7, D8 (confirmed record); D14 (full text).

**M16. Optimal Control Strategy for a Large-Scale Cooling System Using DeepONet** (Unpaywall records the title as "Large-Scale Cooling System Modeling and Control Optimization ...")
- Link: https://doi.org/10.26868/25222708.2025.1317 ; https://publications.ibpsa.org/proceedings/bs/2025/papers/bs2025_1317.pdf
- Authors: Young Sub Kim, Jin-Hong Kim, Hyeong-Gon Jo, Cheol-Soo Park, Eiji Urabe, Junghyon Mun, Yukyung Shin, Yongsung Park
- Peer reviewed: conference paper, Building Simulation 2025 (19th IBPSA Conference, Brisbane).
- Access: full text; an unread lead in the earlier report (D9), read in round three by D14. Code: not found.
- Summary: a DeepONet is trained to imitate a model-predictive controller: given the day's wet-bulb temperature and cooling-load profiles it returns hourly equipment staging. A control-policy surrogate, not a forecaster; low relevance to history inputs.
- Network: two branch MLPs (2 hidden layers x 64 each) whose last hidden layers are concatenated into a shared 32-node output; trunk MLP 2 x 64; inner product with bias. No sequence model.
- Inputs: two 24-element vectors (hourly outdoor wet-bulb temperature and hourly cooling load for the same day, not a history window); trunk = scalar control time point.
- Outputs: six control variables per hour (numbers of chillers, pumps and cooling-tower groups).
- Task/data: control surrogate for a large real cooling plant; labels come from MPC optimisation over a discretised search space; results shown for August 2023 operation. Numeric savings not captured.
- Surfaced by: D9 (unread lead); D14 (full text via Unpaywall -> IBPSA proceedings).

**M17. Physics-Informed Machine Learning for Building Energy Modeling: Towards a Block Structure**
- Link: https://openreview.net/forum?id=bs7u7bijEA
- Authors: anonymous. Peer reviewed: no (ICLR 2027, desk rejected; reason not retrieved). Access: abstract only.
- Summary: notes that DeepONet "is constructed to output a single dynamical variable" and proposes segmented structures (Multi-DeepONet, Multi-Head DeepONet, Multi-Branch DeepONet) for a building-thermodynamics system of three ODEs; these "showed a real gain of performance, compared to standard PINNs and non-physics-informed models". Network details, inputs and outputs: not in the abstract.
- Task/data: building thermal dynamics; data source not stated.
- Surfaced by: D12 (OpenReview API term "deeponet").

**M18. Physics informed Deep-o-Nets as universal approximator for modelling district-level building heating systems**
- Link: https://doi.org/10.1145/3671127.3698712
- Authors: Muhammad Hafeez Saeed, Hussain Kazmi, Geert Deconinck
- Peer reviewed: yes (short paper / poster, pages 246-247), ACM BuildSys 2024. Access: metadata only (no abstract accessible).
- Summary, network, inputs, outputs, data: not found. Same authors as Pi-DON (M7) and ScaleONet (R10), so very likely the first short version of that line of work (inference).
- Surfaced by: D13 (OpenAlex body-text call with the building energy / HVAC domain group).

**M19. Bidirectional Fourier-Enhanced Deep Operator Network for Spatio-Temporal Propagation in Multi-Mode Fibers**
- Link: https://arxiv.org/abs/2512.15474
- Authors: Dinesh Kumar Murugan, Nithyanandan Kanagaraj
- Peer reviewed: no (preprint, Dec 2025). Access: full text; no code.
- Summary: one network learns forward and inverse pulse propagation in multimode fibre. A dedicated temporal branch encodes a 1024-point temporal trace with 1-D spectral convolutions, next to a spatial branch for a 64 x 64 intensity image; about 90x faster than split-step Fourier.
- Network: spatial branch = SpectralConv2D + LayerNorm + MaxPool blocks -> MLP; temporal branch = SpectralConv1D + LayerNorm + MaxPool1D blocks -> MLP; trunk = Fourier-feature embedding of [peak power, distance, direction flag] -> MLP; concatenated branches multiplied element-wise with the trunk; shared MLP decoder with two heads. Sizes not stated.
- Inputs -> outputs: intensity image and temporal trace at one plane; (power, distance, direction) -> spatial field and temporal trace at the other plane.
- Task/data: simulated.
- Surfaced by: D15 (arXiv API all:"deep operator networks").

### 6. Variable-length, irregularly sampled and set-valued inputs

See also: A4 (zero-padded variable-length attention branch), H6 (time-stamped random subsamples), F1 (kernel construction from scattered observations), A10 (missing-beam mask), T8 (irregular spatial sensors).

**V1. B-LSTM-MIONet: Bayesian LSTM-based Neural Operators for Learning the Response of Complex Dynamical Systems to Length-Variant Multiple Input Functions**
- Link: https://arxiv.org/abs/2311.16519
- Authors: Zhihao Kong, Amirhossein Mollaali, Christian Moya, Na Lu, Guang Lin
- Peer reviewed: no (preprint, Nov 2023; OpenAlex lists arXiv only, 2 citations).
- Access: full text in D1 (truncated in the power section), D3, D4, D6, D7; pages 1-8 in D5. Code not found.
- Summary: a MIONet with an LSTM "memory" branch that compresses a variable-length input (or state) history, a second branch for the current state and a trunk for the step size, giving a one-step-ahead local operator for real-time data that grows over time. Bayesian uncertainty via replica-exchange SGLD (ensemble of 300). The paper criticises Causality-DeepONet (zero-padded data can distort predictions) and S-DeepONet (fixed windows).
- Network: branch 1 = FNN on x(t_n); branch 2 = FNN (lift each step) -> LSTM (sequence to one hidden state) -> FNN; trunk = FNN on h; output = sum_i b_i * beta_i * phi_i. Widths not found.
- Inputs -> outputs: current state; history zero-padded/masked after a random t_n so the effective length varies (D4 adds that times need not be equispaced; D1 describes the histories as equispaced); step size h in [0, h_max] -> next state x(t_n + h), applied recursively for longer horizons.
- Task/data: forecasting / dynamic response; simulated Lorenz-63 and pendulum, plus real Ausgrid solar PV (30-minute data; customers 1-50 train, 91,500 sub-sequences; 51-70 test). Mean relative L2 1.29% / 1.13% (Lorenz), 2.02% / 2.88% (pendulum in/out of distribution). D6 reports about 1.2-1.3% on the PV data; D1, D5 and D7 could not read the PV results section.
- Surfaced by: D1 (query "DeepONet LSTM branch network time series history operator learning"), D3, D4 (non-autonomous systems query), D5 (load/wind/photovoltaic query), D6, D7.
- Round-three addition (D12): code located at https://github.com/moodykong/bayesian-lstm-mionet (branch dev), by the first author. The README confirms the design ("Branch 1 is an FNN over the current state x(t). Branch 2 is the FNN-LSTM-FNN ..." over "a masked, variable-length history of the input function (or of the state, for autonomous systems)") and the evaluation on "real rooftop PV generation from the Ausgrid dataset".

**V2. Time Resolution Independent Operator Learning (NCDE-DeepONet)**
- Link: https://arxiv.org/abs/2507.02524 ; journal listing https://www.sciencedirect.com/science/article/pii/S0045782525008588
- Authors: Diab W. Abueidda, Mbebo Nonna, Panos Pantidis, Mostafa E. Mobasher
- Peer reviewed: D1 and D6 infer CMAME 2025 from the ScienceDirect PII (page not opened); D3 and D4 record a preprint; D7 says a journal version exists but name not confirmed.
- Access: full text (first 100k characters; appendix with layer sizes not read) in D1, D4, D7; abstract only in D3 and D6. Code not found.
- Summary: replaces the discrete GRU branch with a neural controlled differential equation driven by a spline-interpolated path of the input, so the branch is continuous in time and independent of the input sampling rate; the trunk takes explicit space-time coordinates.
- Network: series -> cubic Hermite / natural spline control path -> initial map -> learned vector field integrated with an adaptive solver (Tsit5/Dopri8, adjoint) -> terminal state -> linear projection -> branch vector; trunk MLP with layer norm on (x, y, t); inner product.
- Inputs -> outputs: time series of boundary/load signals, possibly irregularly sampled; trained at about 99 points and tested at 49 and 198 without retraining -> field value at arbitrary (x, y, t).
- Task/data: surrogate; simulated FE (transient Poisson 3,750; elastodynamics 3,134; thermoelasticity 5,000). Elastodynamics mean relative L2 6.77e-3 versus 1.12e-2 for a GRU-DeepONet.
- Surfaced by: D1 (neural ODE / neural CDE query), D3, D4, D6 (irregular time series query), D7; lead in D2 and D5.

**V3. Variable-Input Deep Operator Networks (VIDON)**
- Link: https://arxiv.org/abs/2205.11404
- Authors: Michael Prasthofer, Tim De Ryck, Siddhartha Mishra
- Peer reviewed: no venue found (preprint, May 2022). Access: full text. Code not found.
- Summary: a permutation-invariant branch over a variable-size set of sensor readings; number and location of sensors can change per sample. Heavier than DeepONet/FNO.
- Network: coordinate encoder + value encoder summed into a sensor token; H heads, each a softmax-weighted sum over sensors; head outputs concatenated -> MLP -> branch coefficients; trunk gives p+1 outputs.
- Inputs -> outputs: a set of m <= M pairs (x_j, u(x_j)) -> output function at query y.
- Task/data: PDE surrogates; simulated. Mean relative L2 (Darcy / Allen-Cahn / Navier-Stokes): regular grid 1.29% / 0.26% / 5.22%; up to 20% sensors missing 1.77% / 0.63% / 5.64%; random locations 2.58% / 1.21% / 8.35%. Not tested on temporal inputs.
- Surfaced by: D6 (VIDON query); D8 seed.

**V4. SetONet: A Set-Based Operator Network for Solving PDEs with Variable-Input Sampling**
- Link: https://arxiv.org/abs/2505.04738
- Authors: Stepan Tretiakov, Xingjian Li, Krishna Kumar
- Peer reviewed: not confirmed (arXiv; CMAME named as venue or submission target). Access: full text + code (https://github.com/st-ep/SetONet).
- Summary / network: Deep Sets branch: Fourier-feature positional encoding of each coordinate concatenated with the value; element-wise MLP (2 x 256 -> 32-d); pooling by multi-head attention (4 heads, one learnable query); set-level MLP -> p coefficients; trunk MLP 3 x 256; p = 32 or 128. Attention pooling beat mean and sum pooling under drop-off.
- Inputs -> outputs: variable-size set of (location, value) pairs -> output function at y.
- Task/data: PDE surrogates; simulated. Relative L2 with 20% sensor drop-off 3.5e-3 to 8.1e-3. The comparison to VIDON is unconfirmed (versions conflict).
- Surfaced by: D6.

**V5. Deep set based operator learning with uncertainty quantification (UQ-SONet)**
- Link: https://arxiv.org/abs/2509.25646
- Authors: Lei Ma, Ling Guo, Hao Wu, Tao Zhou
- Peer reviewed: no (preprint, Sep 2025; v2 May 2026). Access: full text in D2; abstract only in D6. Code not found.
- Summary / network: each (sensor location, value) pair -> separate location and value networks summed into a token; attention heads pool tokens into a permutation-invariant embedding; branch nets take the embedding and a CVAE latent; trunk takes the query; inner product (p = 100); negative ELBO.
- Inputs -> outputs: sparse, variable-count sensor sets (no time-series inputs) -> distribution over the solution at the query.
- Task/data: deterministic and stochastic PDEs; simulated. Baseline VIDON.
- Surfaced by: D2 (positional-encoding query), D6 (Bayesian DeepONet query).

**V6. DeepOSets: Non-Autoregressive In-Context Learning with Permutation-Invariance Inductive Bias**
- Link: https://arxiv.org/abs/2410.09298 (D7 cites a snippet under arXiv 2410.20100; the two identifiers were not reconciled)
- Authors: Shao-Ting Chiu, Junyuan Hong, Ulisses Braga-Neto
- Peer reviewed: not found (arXiv; v4 Oct 2025). Access: abstract only.
- Summary / network: a DeepSets encoder (Set Transformer for the d = 20 case) in front of the DeepONet branch; the query goes to the trunk. Deliberately permutation-invariant, i.e. it discards ordering.
- Inputs -> outputs: a variable-size set of (x, y) example pairs + query -> predicted value. Task/data: in-context regression; synthetic.
- Surfaced by: D2, D6, D7 (snippet).

**V7. Variational Set Operator Networks: Uncertainty-Aware Meta-Learning via Probabilistic Neural Operators (VSON)**
- Link: https://eprints.gla.ac.uk/392411/1/392411.pdf ; https://openalex.org/W7203567191
- Authors: William Ryan, Dirk Husmeier, Vladislav Vyshemirsky
- Peer reviewed: yes, Transactions on Machine Learning Research (08/2026), OpenReview id rLgrHnZtzh.
- Access: full text, methods section read (partial), upgraded in round three by D14 from metadata only. Code: not found.
- Summary / network: SetONet-style permutation-invariant branch (shared MLP on each context pair (x_i, y_i), invariant aggregation, MLP to coefficients) whose outputs are treated as variational latents with posterior q(b | C); deterministic trunk; inner product defines a predictive distribution. Trained by randomly partitioning observations into context and target sets; benchmarked against Neural Process baselines.
- Inputs -> outputs: variable-size set of context pairs; query -> predictive distribution. Datasets and numbers not captured.
- Surfaced by: D6 (snippet), D8 (record confirmed), D14 (partial full-text upgrade).

**V8. A Resolution Independent Neural Operator (RINO / RI-DeepONet)**
- Link: https://arxiv.org/abs/2407.13010 ; DOI 10.1016/j.jcp.2025.114233
- Authors: Bahador Bahmani, Somdatta Goswami, Ioannis G. Kevrekidis, Michael D. Shields
- Peer reviewed: yes, Journal of Computational Physics 539 (2025) 114233. Access: abstract only (+ search summary).
- Summary / network: learns a dictionary of continuous basis functions (SIREN) from point-cloud data; each arbitrarily sampled input is projected onto the dictionary and the fixed-length coefficients feed a standard DeepONet. Needs an offline dictionary phase and fine-enough sampling.
- Task/data: surrogate; simulated.
- Surfaced by: D6.

**V9. BelNet: Basis enhanced learning, a mesh-free neural operator**
- Link: https://arxiv.org/abs/2212.07336
- Authors: Zecheng Zhang, Wing Tat Leung, Hayden Schaeffer
- Peer reviewed: yes, Proceedings of the Royal Society A, 2023. Access: abstract only.
- Summary: no fixed input discretisation required; grids may differ between samples. Network [background, not re-verified]: a projection net takes sensor locations and produces projection weights applied to sensor values, followed by a construction net (trunk) on the query.
- Task/data: PDE surrogates; simulated.
- Surfaced by: D6.

**V10. A discretization-invariant extension and analysis of some deep operator networks**
- Link: https://arxiv.org/abs/2307.09738
- Authors: Zecheng Zhang, Wing Tat Leung, Hayden Schaeffer
- Peer reviewed: not confirmed (a search summary gives Journal of Computational and Applied Mathematics 2025). Access: abstract only.
- Summary: generalises BelNet with a universal approximation proof; inputs can be sampled at different sensor locations in training and testing. Simulated multiscale PDEs.
- Surfaced by: D6.

**V11. ON-Traffic: An Operator Learning Framework for Online Traffic Flow Estimation and Uncertainty Quantification from Lagrangian Sensors**
- Link: https://arxiv.org/abs/2503.14053
- Authors: Jake Rap, Amritam Das
- Peer reviewed: no (preprint, March 2025).
- Access: full text + code (https://github.com/STC-Lab/ON-Traffic), upgraded in round three by D14 from abstract only.
- Summary: a VIDON-style set-encoder branch ingests a variable number of probe-vehicle observations from the last 2 minutes plus a known downstream boundary signal, and outputs density and velocity with uncertainty over the past window and the next 8 minutes; it is re-run in a receding horizon. It is the one set-encoder DeepONet found that is applied to time-stamped observations.
- Network: branch adapted from VIDON with time added: each observation has coordinates (location, time, ID) and values (density, velocity) encoded by separate MLPs and summed; H attention-style heads with softmax weights; head outputs concatenated and mapped to mean and uncertainty coefficients. Trunk = MLP producing p basis functions. Fusion = element-wise product followed by a nonlinear decoder MLP; a fundamental-diagram MLP maps density to velocity. Sizes not stated in the text read.
- Inputs: probe tuples over [t_c - 2 min, t_c]; boundary density over [t_c - 2 min, t_c + 8 min]; trunk receives (x, t) query points; training uses random probe subsampling and a random time shift.
- Outputs: density and velocity fields with standard deviations (Gaussian negative log-likelihood) over the past window and an 8-minute horizon.
- Task/data: online estimation and short forecasting; simulated only (Godunov solver of the LWR model; SUMO). Test MSE / MAE with 100 / 1,000 / 10,000 training scenarios: Godunov 0.046 / 0.141, 0.024 / 0.080, 0.006 / 0.025. No numeric baselines. Inference about 5 ms.
- Surfaced by: D5; D14 (full-text upgrade).
- Used as a baseline elsewhere (D13): in DETNO (arXiv 2508.19389, a transformer neural operator with a diffusion refiner; simulated LWR traffic data), the ON-Traffic DeepONet is last of three models: step-1 MSE 0.009 versus 0.003 (GNOT) and 0.002 (DETNO); step-8 MSE 0.279 versus 0.019 and 0.008, a 31-fold error growth over eight autoregressive rollout steps against 4-fold for DETNO.

**V12. "RLNO": robust latent neural operator with an OPERATOR-RNN encoder (ICLR 2025 Conference Submission 103; title and decision unverified)**
- Link: https://openreview.net/forum?id=QIsnwejVYE
- Authors: not found. Peer reviewed: submitted to ICLR 2025; decision not found; exact title not found.
- Access: three official reviews and the author rebuttals only; no abstract, no PDF.
- Summary (from reviews and rebuttals): a VAE-style latent neural operator for noisy and sparse observations. An RNN-based encoder reads a short sequence of sparse prior observations of a new system and produces the posterior of a latent initial state; a DeepONet evolves the latent state; a decoder reconstructs the observed state.
- Network: the authors say the design is "inspired by the ODE-RNN encoder" of Latent ODE, with an "OPERATOR-RNN encoder" in which an operator solve replaces the ODE solve between irregularly spaced observations; the operator computation is done in latent space "by directly feeding the spatial variable x and temporal variable t into the trunk network".
- Inputs: parameter / input function plus T_enc sparse, irregularly spaced, noisy observations into the encoder; (x, t) into the trunk.
- Outputs: system state at any time in the training interval (not autoregressive; the authors concede "direct extrapolation tasks over time present challenges for all DeepONet and its extension methods").
- Task/data: simulated (ODE systems, diffusion-reaction, Kuramoto-Sivashinsky, 2D Navier-Stokes). Initial ratings 5, 3 and 3. Reviewers asked for an ablation against ODE-RNN and judged that the framework "closely resembles" Latent ODE.
- Surfaced by: D12 (OpenReview API term "deeponet"; local filter on time series / sequence / irregular).

**V13. BLISSNet: Deep Operator Learning for Fast and Accurate Flow Reconstruction from Sparse Sensor Measurements**
- Link: https://arxiv.org/abs/2602.24228
- Authors: Maksym Veremchuk, K. Andrea Scott, Zhao Pan
- Peer reviewed: no (preprint, Feb 2026). Access: full text; no code.
- Summary: a "DeepONet-like" interpolator (transformer branch over sensor sets, SIREN trunk) reconstructs fields from sparse sensors and is used inside a nudging data-assimilation loop. Time is handled entirely by the outer loop; the network is snapshot-based.
- Network: branch = OFormer encoder (Galerkin transformer) over sensor coordinates and values + cross-attention + coefficient decoder giving K = 512 or 1024 coefficients; trunk = SIREN, 3 layers x 512; weighted sum.
- Inputs -> outputs: one set of 30-250 sensor readings with positions; grid coordinates -> full field.
- Task/data: simulated (2-D Navier-Stokes; quasi-geostrophic flow).
- Surfaced by: D15 (arXiv API all:deeponet).

### 7. Autoregressive, time-marching and time-integrator rollout

See also: A5, H1, H5 (sliding-window rollout), R8, R9 (one-step recurrent-branch models), M3 (bundled rollout), L3 (latent bundled rollout), V1 (recursive local operator).

#### 7a. Recursive propagators fed their own last output

**T1. Long-time integration of parametric evolution equations with physics-informed DeepONets**
- Link: https://arxiv.org/abs/2106.05384 ; DOI 10.1016/j.jcp.2022.111855
- Authors: Sifan Wang, Paris Perdikaris
- Peer reviewed: yes, Journal of Computational Physics 475 (2023) 111855. Access: full text + code (https://github.com/PredictiveIntelligenceLab/Long-time-Integration-PI-DeepONets).
- Summary: a physics-informed DeepONet maps an initial condition to the solution on a short interval [0, dt]; long horizons are reached by feeding the prediction at dt back in as the next initial condition. Error accumulation is acknowledged without a specific remedy.
- Network: "modified fully-connected" branch and trunk with two gating sub-networks, 5-8 layers x 100-200 units; dot product.
- Inputs -> outputs: initial state at m sensors (one past state); (x, t) with local t in [0, dt] -> solution over the interval.
- Task/data: PDE/ODE surrogate; no paired data (physics-informed), simulated references.
- Surfaced by: D3 (seed; WebSearch on the title); D8 seed (231 citing works; D3's own citation request for it was rate-limited).

**T2. Learning the dynamical response of nonlinear non-autonomous dynamical systems with deep operator neural networks** (arXiv title: "On Learning the Dynamical Response of Nonlinear Control Systems with Deep Operator Networks")
- Link: https://arxiv.org/abs/2206.06536 ; DOI 10.1016/j.engappai.2023.106689
- Authors: Guang Lin, Christian Moya, Zecheng Zhang
- Peer reviewed: yes, Engineering Applications of Artificial Intelligence 125 (2023) 106689 (D3, D4, D8); D7 recorded venue not found.
- Access: full text (D3, D4); abstract only (D7). No code URL.
- Summary: learns the local solution operator of a controlled ODE system, (current state, local control input) -> state after an arbitrary step, applied recursively; a second scheme wraps it in a data-driven RK-2 step. Cumulative error bounds are proved. The plain recursive DeepONet failed on an oscillatory out-of-distribution input where the RK version gave 7.7% / 11.3% error. Markov: no memory beyond the state.
- Network: modified fully-connected branch and trunk; per-state dot product; sizes not found.
- Inputs -> outputs: branch = [x(t_n), control at n_s local sensors (1 or 2), relative sensor locations]; trunk = step size h_n -> next state.
- Task/data: system identification; simulated (Lorenz-63, predator-prey, pendulum, cart-pole, generator).
- Surfaced by: D3 (seed), D4, D7; D8 seed.

**T3. On Approximating the Dynamic Response of Synchronous Generators via Operator Learning: A Step Towards Building Deep Operator-based Power Grid Simulators**
- Link: https://arxiv.org/abs/2301.12538
- Authors: Christian Moya, Amirhossein Mollaali, Guang Lin, Meng Yue
- Peer reviewed: manuscript header names Electric Power Systems Research (year/DOI not found). Access: full text (D3); abstract only (D4). Code not found.
- Summary: the T2 local-operator idea for a generator interacting with the grid, plus a residual DeepONet that learns the error of an approximate model and a DAgger-style data-aggregation loop to fix the train/rollout distribution mismatch.
- Network: modified FC branch and trunk, leaky ReLU, dot product; sizes not stated.
- Inputs -> outputs: current state + interacting grid variables at m sensors over the step; trunk = h_n -> next state (or increment, or model error).
- Task/data: power-system surrogate; simulated.
- Surfaced by: D3 (arXiv API), D4; snippet in D5.

**T4. DeepPropNet - A Recursive Deep Propagator Neural Network for Learning Evolution PDE Operators**
- Link: https://arxiv.org/abs/2202.13429
- Authors: Lizuo Liu, Wei Cai
- Peer reviewed: D3 records a preprint (2022); D8's OpenAlex record gives Beijing Journal of Pure and Applied Mathematics 2025. Access: full text; no code.
- Summary: one causality POD-DeepONet propagator trained for a short time block and re-used recursively, each block starting from the previous block's end displacement and velocity.
- Network: sum of a vanilla DeepONet (initial-data branch x time trunk) and a causal DeepONet (source-coefficient branch x time trunk), contracted with a fixed Fourier spatial basis.
- Inputs -> outputs: initial displacement and velocity; Fourier coefficients of the source up to time t; time -> u(x, t) inside the block.
- Task/data: wave-equation surrogate; simulated. Errors 3.2% versus 3.4% with predicted versus exact block initial conditions.
- Surfaced by: D3 (arXiv API).

**T5. Transfer Learning Enhanced DeepONet for Long-Time Prediction of Evolution Equations**
- Link: https://arxiv.org/abs/2212.04663
- Authors: Wuzhe Xu, Yulong Lu, Li Wang
- Peer reviewed: AAAI Conference on Artificial Intelligence per Semantic Scholar metadata (unconfirmed). Access: full text + code (https://github.com/woodssss/TL-PI-DeepONet).
- Summary: a physics-informed DeepONet approximates a one-step propagator; at each time frame the last branch layer is re-fitted by least squares with hidden layers frozen. Stability theorem: K-step error <= delta*K*(1+delta)^K for non-expansive propagators.
- Network: vanilla DeepONet, modified FC nets, 5-6 layers x 100, p = 100 or 120.
- Inputs -> outputs: solution at the current step on a fixed grid (one past state); space-only trunk -> solution one step ahead.
- Task/data: PDE surrogate (reaction-diffusion, Allen-Cahn, Cahn-Hilliard, Navier-Stokes, radiative transfer); simulated.
- Surfaced by: D3 (arXiv API; seed), D7.

**T6. Improving physics-informed DeepONets with hard constraints**
- Link: https://arxiv.org/abs/2309.07899
- Authors: Ruediger Brecht, Dmytro R. Popovych, Alex Bihlo, Roman O. Popovych
- Peer reviewed: not found. Access: full text + code (https://github.com/RudigerBrecht/hardConstraintDeepONet).
- Summary: the initial/boundary condition is built exactly into the output ansatz, so repeated application for time-stepping gives a globally continuous solution; NRMSE cut by 44-92% versus soft constraints.
- Network: MLP branch and trunk (40-60 units, 4-5 layers) combined through a trainable rank-two tensor.
- Inputs -> outputs: initial data; (t, x) on a short interval -> solution on the interval, final state re-fed.
- Task/data: PDE/ODE surrogate; collocation only.
- Surfaced by: D3 (arXiv API).

**T7. Phase-Field DeepONet: Physics-informed deep operator neural network for fast simulations of pattern formation governed by gradient flows of free-energy functionals**
- Link: https://arxiv.org/abs/2302.13368
- Authors: Wei Li, Martin Z. Bazant, Juner Zhu
- Peer reviewed: not found. Access: full text; no code.
- Summary / network: DeepONet as explicit time-stepper u_k -> u_{k+1}, trained without labels by a minimising-movement functional; FC branch (2 x 100) and trunk (3 x 100) in 1D, CNN branch in 2D.
- Inputs -> outputs: current state at sensors (one past state); spatial coordinates -> next-state field, fed back.
- Task/data: Allen-Cahn / Cahn-Hilliard surrogate; simulated. Error accumulation acknowledged, suggestions only.
- Surfaced by: D3.

**T8. Learning time-dependent PDE via graph neural networks and deep operator network for robust accuracy on irregular grids (GraphDeepONet)**
- Link: https://arxiv.org/abs/2402.08187
- Authors: Sung Woong Cho, Jae Yong Lee, Hyung Ju Hwang (co-authors [background, not re-verified] in D6)
- Peer reviewed: D3 not found; D6: Journal of Computational Physics 2025 (per ScienceDirect PII) and an ICLR 2024 workshop. Access: full text (D3); abstract only (D6).
- Summary: autoregressive DeepONet whose branch is a message-passing GNN over arbitrary sensor locations. Time enters through dt in the branch aggregation, not the trunk, which enables time extrapolation; rollout happens in the latent node state.
- Network: encoder MLP on (u_i, x_i); message passing on a kNN graph; soft-attention aggregation giving p coefficients; trunk MLP on x; inner product.
- Inputs -> outputs: state at N irregular sensors at the current time -> solution at arbitrary x for K bundled future frames.
- Task/data: PDE surrogate (Burgers, shallow water, Navier-Stokes); simulated. Trained on [0, 2], extrapolated to [2, 4] (qualitative).
- Surfaced by: D3, D6.
- Round-three resolution of the peer-review conflict (D12, OpenReview): the full paper "GraphDeepONet: Learning to simulate time-dependent partial differential equations using graph neural network and deep operator network" was rejected at ICLR 2024 (https://openreview.net/forum?id=u7LFI98JI6); the shorter paper with the title of this entry was accepted as a poster at the AI4DiffEqtnsInSci workshop at ICLR 2024 (https://openreview.net/forum?id=VyJEnaHmlM). One ICLR reviewer (rating 5) questioned the motivation for combining GNNs with DeepONet. D6's Journal of Computational Physics 2025 record (from a ScienceDirect PII) was not re-checked.

**T9. A Framework for Combustion Chemistry Acceleration with DeepONets (React-DeepONet)**
- Link: https://arxiv.org/abs/2304.12188
- Authors: Anuj Kumar, Tarek Echekki
- Peer reviewed: conference paper, 13th U.S. National Combustion Meeting, 2023. Access: full text (no own code).
- Summary / network: maps a thermochemical state to its evolution over a short window, advanced recursively; a "ShiftNet" augments the trunk input; a latent variant runs in a 3-variable autoencoder space. FC branch e.g. [5,80,80,200], trunk [1,80,80,200].
- Inputs -> outputs: current state of representative scalars; time within (0, dt) -> scalars at t; state at dt re-fed.
- Task/data: stiff chemistry; simulated (Cantera).
- Surfaced by: D3.

**T10. Learning stiff chemical kinetics using extended deep neural operators**
- Link: https://arxiv.org/abs/2302.12645
- Authors: Somdatta Goswami, Ameya D. Jagtap, Hessam Babaee, Bryan T. Susi, George Em Karniadakis
- Peer reviewed: not found. Access: full text; no code URL.
- Summary / network: DeepONet, autoencoder-DeepONet and partition-of-unity DeepONet learn the propagator; the output at the 1000th step is re-fed. FC branch [14,128,128,128,120], trunk [1,128,128,128,120].
- Inputs -> outputs: thermochemical state (+ equivalence ratio, T0); time offset -> state at four future offsets.
- Task/data: simulated (incl. 2D turbulent-flame DNS). Sub-linear error growth reported.
- Surfaced by: D3.

**T11. Bridging Machine Learning and Cosmological Simulations: Using Neural Operators to emulate Chemical Evolution**
- Link: https://arxiv.org/abs/2503.10736 ; DOI 10.33232/001c.142225
- Authors: Pelle van de Bor, John Brennan, John A. Regan, Jonathan Mackey
- Peer reviewed: yes, Open Journal of Astrophysics.
- Access: full text, upgraded in round three by D14 from abstract only. Code: not found.
- Summary: a plain DeepONet maps an initial chemical state and a time step to the later state; iterating it reveals growing error and loss of mass conservation. The earlier report's "iterative DeepONet variants" are the same network applied repeatedly.
- Network: four MLP variants (6 x 128, 3 x 1024, 16 x 64, 16 x 512), ReLU; branch 11 inputs, trunk 1 input. No recurrent structure.
- Inputs: nine species densities, total density and internal energy at t = 0 into the branch; trunk = final time t_f.
- Outputs: the eleven quantities at t_f in one step; for rollout the output is fed back (a 1-year step applied 1,000 times in the stability test).
- Task/data: simulated; 1e7 training and 1e6 test samples labelled with Grackle. Average relative error of order 1e-3; errors grow with iteration and total density is not conserved; speed-up up to 6x (abstract) or 8x (body).
- Surfaced by: D3; D14 (full-text upgrade).

**T12. Comparative performance evaluation of DeepONet architectures for dam-break hydrodynamic simulations ("Markov DeepONet")**
- Link: https://doi.org/10.1016/j.wse.2026.01.004
- Authors: Lu-hua Gu, Xi-jun Lai
- Peer reviewed: yes, Water Science and Engineering, 2026. Access: abstract only.
- Summary: compares vanilla, physics-informed and Markov (state-to-next-state) DeepONets. Vanilla is most accurate (its error is 37.9% of M-DeepONet's) but data-hungry; M-DeepONet "suffered from error accumulation in noisy scenarios". Network details, inputs and outputs: not found. Simulated.
- Surfaced by: D8.

**T13. State-space modeling for electrochemical performance of Li-ion batteries with physics-informed deep operator networks (PI-MIONet)**
- Link: https://doi.org/10.1016/j.est.2023.109244 ; open version read: https://ira.lib.polyu.edu.hk/bitstream/10397/108547/1/1-s2.0-S2352152X23026427-main.pdf
- Authors: Qiang Zheng, Xiaoguang Yin, Dongxiao Zhang
- Peer reviewed: yes, Journal of Energy Storage 73 (2023) 109244.
- Access: full text, upgraded in round three by D14 from abstract only. Code: not found.
- Summary: a label-free physics-informed MIONet replaces the state-transition function of a battery state-space model: it advances the lithium concentration profile from step k to k+1 given the applied current, and is then used inside an unscented Kalman filter.
- Network: two branch nets and one trunk; branch 1 takes the applied current (input dimension 1), branch 2 the concentration profile of an electrode particle at 21 points; each branch four hidden layers x 200; trunk takes coordinates; MIONet merge.
- Inputs: previous-step concentration (21 values) as "initial condition" and the scalar current as "boundary condition"; no longer history (Markov).
- Outputs: concentration at the next step (recursive state advance), then terminal quantities via the filter.
- Task/data: simulated (extended single-particle model). The authors "admit that only scenarios with constant current can be adopted" because branch 1 sees a scalar; dynamic current would need an additional branch receiving the current function (future work). Numeric errors not captured.
- Surfaced by: D8, D9; D14 (full-text upgrade via Unpaywall -> PolyU repository).

#### 7b. Time-derivative output inside a numerical integrator

**T14. TI-DeepONet: Learnable Time Integration for Stable Long-Term Extrapolation**
- Link: https://arxiv.org/abs/2505.17341
- Authors: Dibyajyoti Nayak, Somdatta Goswami
- Peer reviewed: CMAME 2026 (D8 OpenAlex; D3 via Semantic Scholar and an NSF PAR record; no journal reference on arXiv). Access: full text + code (https://github.com/Centrum-IntelliPhysics/TI-DeepONet-for-Stable-Long-Term-Extrapolation).
- Summary: the DeepONet outputs du/dt; an RK4 integrator is embedded in the training loop and a different scheme (AB2/AM3) and step can be used at inference. TI(L)-DeepONet adds a small network predicting state-dependent RK4 stage weights. It deliberately keeps a Markov structure rather than adding memory.
- Network: standard branch-trunk dot product; Fourier-feature trunk; auxiliary weight net of 2 tanh layers + 4-way softmax; layer tables not read.
- Inputs -> outputs: current state on the grid; spatial coordinates only -> du/dt field, integrated to the next state.
- Task/data: PDE surrogate; simulated. Trained on about the first half of the horizon, tested to about twice the training interval: 1D Burgers final-time relative L2 0.046 versus 1.72 (autoregressive DeepONet) and 0.33 (full rollout). The abstract claims about 96.3% and 83.6% error reductions; v1 reported about 81% / 70% (numbers differ by version). FNO-AR beat it on rotating advection-diffusion. Author-reported; no independent replication found.
- Surfaced by: D3 (seed), D7; context in D4; D8 seed.

**T15. Physics-Informed Time-Integrated DeepONet: Temporal Tangent Space Operator Learning for High-Accuracy Inference (PITI-DeepONet)**
- Link: https://arxiv.org/abs/2508.05190 ; DOI 10.1016/j.cma.2026.118917
- Authors: Luis Mandl, Dibyajyoti Nayak, Tim Ricken, Somdatta Goswami
- Peer reviewed: yes, CMAME 2026. Access: full text + code link (https://github.com/lmandl/PITI-DeepONet, "upon publication").
- Summary / network: dual-output DeepONet (reconstructed state + temporal tangent) trained with PDE-residual or hybrid losses; the tangent is integrated with Euler, RK4, ABM2 or implicit Euler; the reconstruction residual is an online error indicator (Pearson 0.97-0.9996 with true error). Branch MLP or CNN, trunk MLP, p = 64-256.
- Inputs -> outputs: current state only; space -> state and du/dt.
- Task/data: PDE surrogate; simulated. Mean relative L2 reductions versus full rollout / autoregressive: heat 84% / 79%, Burgers 87% / 98%, Allen-Cahn 42% / 89%, KS 58% / 61%.
- Surfaced by: D3, D7.

**T16. Temporal Extrapolation of Elastic Seismic Wave Propagation in Layered Media Using Neural Operators**
- Link: https://arxiv.org/abs/2611.25130
- Authors: Dibyajyoti Nayak, Yuze Pu, Kami Mohammadi, Somdatta Goswami
- Peer reviewed: no (preprint, Nov 2026). Access: full text + code link ("upon publication").
- Summary / network: TI-DeepONet predictor plus an FNO residual corrector, trained jointly. Four branch sub-networks (reference stress, velocity, base traction, time) fused multiplicatively/additively; Fourier-feature depth trunk. Annealed Gaussian noise on the input velocity during training.
- Inputs -> outputs: two past velocity levels, two levels of stress and excitation, and two times, each in its own branch; depth z -> velocity rate -> RK4 -> FNO correction.
- Task/data: simulated layered soil columns. Extrapolation to twice the training duration with NRMSE 0.6-2.8% (one profile 13.1%); stress and excitation are still supplied from the reference, so fully autonomous rollout is not established.
- Surfaced by: D3.

**T17. ANCHOR: Error-Controlled Adaptive Numerical Correction for Neural Operator Time Marching**
- Link: https://arxiv.org/abs/2512.19643
- Authors: Rajyasri Roy, Dibyajyoti Nayak, Somdatta Goswami
- Peer reviewed: no (preprint). Access: full text + code (https://github.com/Centrum-IntelliPhysics/ANCHOR).
- Summary: a pretrained TI-DeepONet marches in time; a moving average of the normalised PDE residual triggers a classical solver for a fixed number of steps. Inputs/outputs as T14. Simulated; Allen-Cahn about 33% lower peak error at about 75% less time than the solver.
- Surfaced by: D3 (citations of TI-DeepONet).

**T18. Learning to Control PDEs with Differentiable Predictive Control and Time-Integrated Neural Operators**
- Link: https://arxiv.org/abs/2511.08992
- Authors: Dibakar Roy Sarkar, Jan Drgona, Somdatta Goswami
- Peer reviewed: no venue stated (preprint; v3 read).
- Access: full text + code (https://github.com/Centrum-IntelliPhysics/PDEControl_DPC), upgraded in round three by D14 from abstract only.
- Summary: a TI-DeepONet that outputs du/dt and is integrated by RK4 serves as a differentiable plant model for training a neural control policy offline.
- Network: two branches (state and control) and a trunk, element-wise product summed over p basis functions; sizes deferred to the TI-DeepONet paper. Policy = MLP with SiLU and bounded tanh output.
- Inputs: current state and current control only (Markovian, no history); trunk = spatial coordinate.
- Outputs: time derivative, integrated by RK4 with dt = 1e-3 over horizons T = 0.4 (heat) and 0.3 (Burgers, Fisher-KPP).
- Task/data: simulated; 3,000 training samples per PDE. Surrogate relative L2 1.64e-2 (heat), 9.24e-2 (Burgers), 1.18e-2 (Fisher-KPP). Policy versus nonlinear MPC: similar MSE on heat and Fisher-KPP, about one order worse on Burgers, at 1e-4 s per step versus seconds.
- Surfaced by: D3, D7 (snippet); D14 (full-text upgrade).

**T19. Unsupervised operator learning approach for dissipative equations via Onsager principle (DOOL)**
- Link: https://arxiv.org/abs/2508.07440
- Authors: Zhipeng Chang, Zhenye Wen, Xiaofei Zhao
- Peer reviewed: no (preprint). Access: full text + code (https://github.com/wzhy0777/DOOL).
- Summary / network: a branch-trunk network outputs the flux given the current state, trained label-free; time is advanced externally by forward Euler. MLPs, p = 120 or 180.
- Inputs -> outputs: basis coefficients of the current state; space -> flux. No labelled data. Cahn-Hilliard error about 1e-3 on [0, 1] versus 2e-1 for a supervised DeepONet trained on [0, 0.2].
- Surfaced by: D3.

**T20. PMNO: A novel physics guided multi-step neural operator predictor for partial differential equations**
- Link: https://arxiv.org/abs/2506.01598
- Authors: Jin Song, Kenji Kawaguchi, Zhenya Yan
- Peer reviewed: Neural Networks per Semantic Scholar metadata (unconfirmed). Access: full text + code (https://github.com/JinSong99/PMNO).
- Summary / network: a linear-multistep wrapper around any neural operator (incl. DeepONet-MLP and DeepONet-CNN): the next state is a learnable combination of k past states and operator evaluations, trained with a BDF residual loss and causal weighting.
- Inputs -> outputs: k = 5 past states in a sliding queue, each sampled into the branch -> next state.
- Task/data: PDE surrogate; simulated.
- Surfaced by: D3.

#### 7c. One-shot multi-step prediction that avoids recursion

**T21. Deep Operator Neural Network Model Predictive Control (MS-DeepONet)**
- Link: https://arxiv.org/abs/2505.18008
- Authors: Thomas Oliver de Jong, Khemraj Shukla, Mircea Lazar (all three confirmed on the journal page by D18)
- Peer reviewed: yes. Upgraded in round four by D18: published in IEEE Open Journal of Control Systems, vol. 4, pp. 501-517, 26 Sept 2025, DOI 10.1109/OJCSYS.2025.3614875, open access (CC BY) (https://ieeexplore.ieee.org/document/11181185). Earlier rounds had recorded it as a preprint. Access: full text + code (https://github.com/todejong/Deep-Operator-Neural-Network-Model-Predictive-Control), read from the arXiv version; only the journal abstract was read on Xplore.
- Summary / network: the branch encodes the whole future control sequence, the trunk the current measured state (not time); all N future outputs come from one evaluation; explicitly "without relying on recurrent architectures". Example sizes p = 20, 3 x 40, N = 10.
- Inputs -> outputs: future control sequence; current state (no past history; a remark mentions shifted input/output histories as an alternative) -> N-step output trajectory.
- Task/data: MPC prediction model; simulated (van der Pol, quadruple tank, cart-pendulum). Mean absolute error 0.0958 versus 0.1856 for standard DeepONet (van der Pol). The journal abstract adds that the multi-step DeepONet is proven to be a universal approximator for multi-step sequence prediction, "outperforms standard DeepONet in prediction accuracy and control performance, and achieves significantly lower computation times than Long Short-Term Memory (LSTM) based MPC".
- Surfaced by: D3, D4, D7; noted in D1; D18 (venue check, URL opened https://ieeexplore.ieee.org/document/11181185/).

**T22. Model predictive control for laser thermal processing: operator learning, closed-loop validation, and out-of-distribution analysis**
- Link: https://arxiv.org/abs/2607.13289
- Authors: Smajil Halilovic, Yuchen Zhang, Daniel M. Tartakovsky
- Peer reviewed: no (preprint). Access: full text; no code URL.
- Summary / network: MS-DeepONet with 2 x 128 ReLU nets, p = 100; branch = future laser power, position, velocity over 5 steps; trunk = current peak temperature and temperatures at the 5 future laser locations; one-shot 5-step prediction. Simulated plant.
- Surfaced by: D3.
- Round-three addition (D12): code at https://github.com/SHalilovic/laser-deeponet-mpc, data and trained models at DOI 10.5281/zenodo.24638018. The README says the paper is "Submitted to the Journal of Computational Physics" and lists a second surrogate, "MSD-H (with past data)", beside MS-DeepONet, with LSTM, TiDE and SS-AR baselines. The MSD-H history variant was not read and is not described here.

**T23. HorizON: A Multi-Horizon Deep Operator Network for Property Prediction of Organic Battery Stacks**
- Link: https://arxiv.org/abs/2610.36860
- Authors: Subhash V. S. Ganti et al.
- Peer reviewed: no (preprint).
- Access: full text + code (https://github.com/kuennethgroup/HorizON.git), upgraded in round three by D14 from abstract only.
- Summary: despite the name, HorizON takes no history: the branch receives a static 1807-dimensional description of a battery stack and the trunk the cycle number, so evaluating the trunk at many cycle numbers yields a capacity trajectory. It is not a sequence-input design.
- Network: branch and trunk map to latents whose dot product is passed through fully connected layers; sizes tuned by Optuna per fold, not reported; five cross-validated models feed a meta-learner. No sequence model.
- Inputs: three 600-dimensional polyBERT fingerprints (cathode, electrolyte, anode) + 7 selector variables; trunk = cycle number.
- Outputs: specific capacity and voltage at the requested cycle (direct, up to about 400 cycles); DFT redox potential for scalar targets.
- Task/data: property prediction; 1,068 points across fidelities (457 experimental full-stack cycling points, 414 semi-experimental values, 67 DFT potentials, 130 theoretical capacities). Five-fold average R2 0.87 (capacity) and 0.89 (voltage); meta-learner 0.96 and 0.97. No baselines in the text read.
- Corrected in round three: the earlier report listed HorizON as a "multi-horizon output" variant with data not found. It has no lookback; the "horizon" is simply the trunk coordinate; data are real plus computed.
- Surfaced by: D3; D14 (full-text upgrade).

#### 7d. Solver-coupled time marching, rollout benchmarks and lower-relevance temporal uses

**T24. Time Marching Neural Operator FE Coupling: AI Accelerated Physics Modeling**
- Link: https://arxiv.org/abs/2504.11383
- Authors: Wei Wang, Maryam Hakimzadeh, Haihui Ruan, Somdatta Goswami
- Peer reviewed: CMAME per Semantic Scholar metadata (unconfirmed). Access: full text (first part).
- Summary / network: PI-DeepONet subdomain coupled to finite elements by Schwarz iterations with an embedded Newmark-beta update. Branch 1 = interface displacements at step n; branch 2 (CNN + FNN) = displacement and velocity fields at step n-1; trunk = (x, y). Output: displacement at step n. Simulated.
- Surfaced by: D3.

**T25. Interfacing Finite Elements with Deep Neural Operators for Fast Multiscale Modeling of Mechanics Problems**
- Link: https://arxiv.org/abs/2203.00003 ; DOI 10.1016/j.cma.2022.115027
- Authors: Minglang Yin, Enrui Zhang, Yue Yu, George Em Karniadakis
- Peer reviewed: yes, CMAME. Access: abstract only.
- Summary: DeepONet coupled with FEM, including a time-dependent coupling algorithm. Network details not found. Simulated.
- Surfaced by: D3.

**T26. Data-Efficient Time-Dependent PDE Surrogates: Graph Neural Simulators vs. Neural Operators**
- Link: https://arxiv.org/abs/2509.06154
- Authors: Dibyajyoti Nayak, Somdatta Goswami
- Peer reviewed: Results in Engineering per Semantic Scholar metadata (unconfirmed). Access: abstract only.
- Summary: benchmark; graph simulators with time-derivative output accumulate far less autoregressive error than DeepONet/FNO/GINO baselines on five 2D PDEs. Simulated.
- Surfaced by: D3; title-only in D7.

**T27. Beyond Local Accuracy: Benchmarking the Rollout Reliability of PDE Foundation Models**
- Link: https://arxiv.org/abs/2610.31935
- Authors: Jaewan Park, Seid Koric, Giri Krishnan, Sudhakar Pamidighantam, Surresh Marru
- Peer reviewed: no (preprint). Access: abstract only.
- Summary: seven models incl. a scratch-trained DeepONet; full-horizon error exceeds short-horizon error in 140 of 144 configurations, median amplification 2.04. Simulated.
- Surfaced by: D3.

**T28. Evaluation of Deep Neural Operator Models toward Ocean Forecasting**
- Link: https://arxiv.org/abs/2308.11814
- Authors: Ellery Rajagopal, Anantha N.S. Babu, Tony Ryu, Patrick J. Haley Jr., Chris Mirabito, Pierre F.J. Lermusiaux
- Peer reviewed: yes, OCEANS 2023 (IEEE). Access: full text in D3; abstract only in D5 (which could not confirm that DeepONet was used).
- Summary (D3): a latent DeepONet is used only one-shot on simulated cylinder flow (initial condition -> N snapshots); the ocean cases (data-assimilative reanalyses) use FourCastNet only.
- Surfaced by: D3, D5.
- Companion thesis (D12, abstract only): Ellery M. Rajagopal, "Neural Operator Models as Applied to Fluid Flow Systems and Real Ocean Dynamics", MIT, February 2024, https://hdl.handle.net/1721.1/153847. The landing page does not name DeepONet; whether the thesis adds DeepONet experiments on the ocean data is unverified.
- Re-read in full in round three (D13): the two real-ocean cases (data-assimilative reanalyses) are forecast with FourCastNet only; the latent DeepONet is applied one-shot to simulated cylinder flow (latent dimension 16, p = 4). This confirms the entry.

**T29. Autoregressive Neural Network Benchmark Analysis of the Gray-Scott Equation**
- Link: https://ieeexplore.ieee.org/document/11355409 ; https://doi.org/10.1109/iccia67866.2025.00009
- Authors: Wenfeng Lai, Fangying Song
- Peer reviewed: yes (conference), 2025 10th International Conference (ICCIA), IEEE.
- Access: full text, partial (IEEE Xplore HTML; section II, start of III and sections IV-VI read; the per-model descriptions of U-Net, FFN, FNO and ResNet were not read), upgraded in round four by D16 from abstract only. Tables I, II, V and VII were read by D18 from screenshots of the table images (could contain misread digits). Code: not found.
- Summary: five networks are trained to map the previous frame(s) of a simulated 64 x 64 Gray-Scott field to the next frame and are then rolled out. DeepONet is used only with a one-frame window; it was left out of the ten-frame experiments ("DeepONet is excluded due to its similarity to FFN") ([IEEE Xplore](https://ieeexplore.ieee.org/document/11355409)).
- Network (DeepONet): u(x,y,t) = f_theta(u(t - dt) || Omega) . f_T(x,y) + b, i.e. branch = previous frame concatenated with parameters, trunk = spatial coordinates, dot product plus bias; "we set the time window w_t = 1". Sizes not found.
- Inputs -> outputs: previous frame -> next frame; multi-step by autoregressive rollout.
- Task/data: benchmark; simulated (Gray-Scott, D_A = 1.0, D_B = 0.5, f = 0.055, k = 0.062; the stated frame count does not match the stated step counts; unresolved). 100 epochs, lr 1e-3.
- Results: text gives the ranking qualitatively: FNO has the lowest one-step errors, "UNet and DeepONet follow with good performance", ResNet worst; in rollout "UNet and DeepONet exhibit increasing error with more steps"; "Increasing the time window can help reduce error accumulation by providing more historical context". Table I, single-frame window (MSE / RMSE / MAE / NMSE, read from an image): FNO 0.000001 / 0.003145 / 0.002058 / 0.000003; DeepONet 0.000228 / 0.011133 / 0.005689 / 0.008617; UNet 0.000653 / 0.014514 / 0.004850 / 0.001722; FFN 0.001284 / 0.010892 / 0.006188 / 0.003126; ResNet 0.658035 / 0.810072 / 0.610504 / 1.892902. Table II (test): FNO 0.000001 MSE, DeepONet 0.000396, FFN 0.000757, UNet 0.001284, ResNet 0.047554. DeepONet does not appear in the window-length comparison (Table VII).
- **Unreliable tables**: the D18 reader found them internally inconsistent (RMSE is not the square root of MSE in several rows; the UNet row of Table II repeats three of the four FFN values of Table I; Tables V and VII disagree on which model is best with a ten-frame window). Treat the numbers as indicative only: on these tables a one-frame DeepONet is about two orders of magnitude worse than FNO in MSE and comparable to UNet / FFN.
- Surfaced by: D9; D16 (browser pass, URL opened https://doi.org/10.1109/iccia67866.2025.00009); D18 (table re-read).

**T30. Lower-relevance DeepONet papers with a temporal element (abstract only unless stated; none modifies the handling of a history)**
- "Neural Operators for Power Systems: A Physics-Informed Framework", https://arxiv.org/abs/2511.05216, Karampinis, Ellinas, Vorwerk, Chatzivasileiadis; submitted to PSCC 2026: DeepONets map states and time-varying inputs to full trajectories without stepping. Surfaced by D3 (lead in D4, D5).
- "Time-domain simulation based on physics-informed DeepONet", https://doi.org/10.1016/j.egyai.2026.100838, Pei Zhang, Chenyu Liu, Zhongda Chu, Jun Hao Cao, Chendan Li; Energy and AI 2026: initial operating condition -> generator trajectory. Surfaced by D9.
- "Deep operator network models for predicting post-burn contraction", https://arxiv.org/abs/2411.14555, Husanovic, Egberts, Heinlein, Vermolen; Clinical Biomechanics per Semantic Scholar: one-year predictions, no rollout; simulated. Surfaced by D3.
- DeepM&Mnet (seed check): electroconvection https://arxiv.org/abs/2009.12935 (JCP) and hypersonics https://arxiv.org/abs/2011.03349 (JCP): pre-trained DeepONets as building blocks for multiphysics inference; no time rollout. Surfaced by D3.
- "AMORE: Adaptive Multi-Output Operator Network for Stiff Chemical Kinetics", https://arxiv.org/abs/2510.12999 (JCP, DOI 10.1016/j.jcp.2026.115030): abstract does not describe rollout. Surfaced by D3.
- "Application of DeepONet to predict transient drop motion of the control rod in real-time", https://doi.org/10.1016/j.net.2025.103620, D. Lam, Gil-Yong Lee, Yong-Hwa Park; Nuclear Engineering and Technology 2025: branch = deformation profile; trunk = actuator strokes + time; synthetic data. Surfaced by D8.
- "DeepONet-Model Predictive Control for Solid Oxide Fuel Cells", https://ieeexplore.ieee.org/document/11556727 (https://doi.org/10.1109/aeees69423.2026.11556727). Authors: Jinzhi Yang, Tao Wu, Bo Hu, Changzheng Shao, Yifan Su (**name discrepancy**: the earlier D8/D9 record gave the first author as "Jie Yang"; the Xplore page read by D18 prints "Jinzhi Yang"). Peer reviewed: yes, 2026 8th Asia Energy and Electrical Engineering Symposium (AEEES), 27-30 March 2026, Chengdu. Access: full text (IEEE Xplore HTML, all sections), upgraded in round four by D18 from a one-line record; Table II values are repeated in the text; code not found. Summary: a DeepONet replaces the recursive physics-model prediction inside nonlinear MPC for SOFC voltage regulation; it maps the current state and the planned future control sequence to the N-step output-voltage trajectory in one pass. **Not a history-input model** (current state plus planned future inputs; no window of past measurements). Network: "the branch network encodes the control input sequence u_(k:k+N-1) and produces a set of coefficients b_j, while the trunk network encodes the state x_k together with the prediction index i and outputs basis functions t_j"; plain dot product; layer types, widths and p not found; no sequence model. Inputs: branch = future fuel-flow inputs over the horizon N = 20 at a 1 s sampling time; trunk = current state [q_H2, p_H2, p_H2O, p_O2] concatenated with the step index i. Outputs: terminal voltage at step i = 1..20, direct multi-step by querying the trunk. Task/data: MPC prediction model; simulated (lumped SOFC model under startup transients, step changes and stochastic perturbations; dataset sizes not stated). Results (text): closed-loop tracking RMSE 3.72 V -> 2.11 V and relative error 0.51% -> 0.32% versus conventional MPC with the physics model; computation time 16.65 ms. No open-loop prediction error for the DeepONet itself and no neural baseline; the paper does not explain why the surrogate-based MPC tracks better than the MPC using the model that generated the data. The state-in-trunk, controls-in-branch split is the mirror image of R23. Surfaced by D8, D9; D18 (browser pass, URL opened https://doi.org/10.1109/aeees69423.2026.11556727).
- "Corrosion estimation in floating offshore wind turbine mooring with particle filter coupled with DeepONet predictor", https://doi.org/10.1016/j.apor.2026.105103, Rohit Kumar, Arvind Keprate, Subhamoy Sen; Applied Ocean Research 2026: DeepONet forward model (corrosion descriptors -> platform-motion series) inside a particle filter; simulated. Surfaced by D8, D9.
- "Modeling vehicle dynamics with physics-informed deep operator network", https://doi.org/10.1080/00423114.2025.2526056, Chenkai Tan, Yingfeng Cai, Hai Wang, Long Chen, Yubo Lian; Vehicle System Dynamics 2025: DeepONet maps the state space into a linear time-invariant state space. Surfaced by D8.

**T31. Enabling Local Neural Operators to perform Equation-Free System-Level Analysis**
- Link: https://arxiv.org/abs/2505.02308 ; journal version https://doi.org/10.1038/s42256-026-01265-1
- Authors: Gianluca Fabiani, Hannes Vandecasteele, Somdatta Goswami, Constantinos Siettos, Ioannis G. Kevrekidis
- Peer reviewed: yes, Nature Machine Intelligence 8, 1127-1141 (2026) per Crossref; arXiv v2 read.
- Access: full text + code (https://github.com/Centrum-IntelliPhysics/local-neural-operator-time-stepper-instead-of-just-time-stepper).
- Summary: trains short-horizon ("local in time") DeepONets and randomized RandONets as one-step solution operators and, instead of relying on long autoregressive rollout, embeds them in classical numerical workflows: Jacobian-free Newton-GMRES for steady states, pseudo-arclength continuation, Arnoldi iterations for stability, and projective integration. The authors state that autoregressive application "can suffer from successive error accumulation". Negative result: the gradient-trained DeepONet gave an incomplete Allen-Cahn bifurcation diagram with spurious branches and inaccurate eigenvalues, whereas RandONet reached MSE about 1e-14; plain RandONet rollout on FitzHugh-Nagumo "causes large error accumulation over many iterations".
- Network: DeepONet (Allen-Cahn only): branch and trunk each 6 hidden layers x 100 plus a 300-neuron layer. RandONet: single hidden layer with fixed random features, only output weights trained by linear least squares. Dot product.
- Inputs: branch = current state at m sensors plus the bifurcation parameter (one state, no history); trunk = spatial coordinate.
- Outputs: state after one short step.
- Task/data: simulated (Allen-Cahn, Liouville-Bratu-Gelfand, FitzHugh-Nagumo). Training on consecutive simulator state pairs only; no multi-step loss, noise injection or training on the model's own outputs.
- Surfaced by: D10 (forward citation of Wang & Perdikaris, OpenAlex cites:W3170733857; then a web search on the author list and "local neural operators").

**T32. Equation-Free Coarse Control of Distributed Parameter Systems via Local Neural Operators**
- Link: https://arxiv.org/abs/2509.23975
- Authors: Gianluca Fabiani, Constantinos Siettos, Ioannis G. Kevrekidis
- Peer reviewed: no (preprint, Sept 2025). Access: abstract only.
- Summary: uses the local short-time solution operators of T31 inside Krylov methods to find steady states and a matrix-free Jacobian, builds a reduced slow model and designs LQR and pole-placement controllers that stabilise an unstable steady state of the Liouville-Bratu PDE.
- Network, inputs, outputs: "local neural operators" as short-time steppers (state -> state after a short horizon); network details not found in the abstract.
- Task/data: simulated.
- Surfaced by: D10 (forward citation of Wang & Perdikaris).

**T33. CFDBench: A Large-Scale Benchmark for Machine Learning Methods in Fluid Dynamics**
- Link: https://arxiv.org/abs/2310.05963
- Authors: Yining Luo, Yingfa Chen, Zhen Zhang
- Peer reviewed: not found (arXiv v2, Feb 2024). Access: full text + code (https://www.github.com/luo-yining/CFDBench); the appendix with layer widths was beyond the fetched text.
- Summary: benchmark of 739 CFD cases that evaluates one non-autoregressive DeepONet and three autoregressive DeepONet variants alongside FFN, ResNet, U-Net and FNO. Negative result: "severe error accumulation when performing autoregressive inference"; convolutional models (U-Net, FNO, Auto-DeepONetCNN) accumulate error more than the MLP-branch variants; the non-autoregressive DeepONet stays stable over time but is the worst baseline in absolute error; autoregressive FFN and DeepONet-family models are "at best slightly better than the identity transformation". The paper contradicts itself on which family wins.
- Network: (i) DeepONet (143K parameters): branch = operating parameters, trunk = (x, y, t). (ii) Auto-DeepONet (552K): branch = sampled previous field concatenated with operating parameters, trunk = (x, y). (iii) Auto-EDeepONet (623K): two branches (previous field; parameters) multiplied element-wise. (iv) Auto-DeepONetCNN (743K): CNN branch on the gridded previous field.
- Inputs -> outputs: exactly one previous frame (no longer history) -> next frame, rolled out at inference. Trained one step ahead with teacher forcing; no multi-step loss.
- Task/data: simulated (ANSYS Fluent, 64 x 64 grids; about 302K frames).
- Surfaced by: D10 (arXiv API query all:deeponet AND (abs:autoregressive OR abs:rollout OR abs:"time-marching" ...)).

**T34. Diagnosing Failure Modes of Neural Operators Across Diverse PDE Families**
- Link: https://arxiv.org/abs/2601.11428
- Author: Lennon Shikhman
- Peer reviewed: OpenAlex lists Transactions on Machine Learning Research (2026); the arXiv page names no venue.
- Access: full text + code (https://github.com/lennonshikhman/neural-operator-failure-atlas).
- Summary: stress-tests FNO, a "DeepONet-style" branch-trunk model and CNO (750 trained models) under coefficient, boundary, resolution and rollout-horizon shift. Rollout degradation factors (FNO / DeepONet / CNO): nonlinear Schroedinger 1.449 / 0.705 / 1.020; Navier-Stokes 3.296 / 3.271 / 3.138; Kuramoto-Sivashinsky 1.607 / 0.886 / 1.288. The DeepONet-style model fits worse in distribution but degrades less under rollout; a single-author benchmark with shallow networks (weak evidence).
- Network: branch-trunk, width 128, depth 2. Inputs -> outputs: one-step predictors iterated beyond the training horizon; exact branch sampling not found. Single-step training.
- Task/data: simulated.
- Surfaced by: D10 (arXiv API query for DeepONet + autoregressive / rollout).
- Also surfaced by D15 (arXiv API all:deeponet), which records the venue as Transactions on Machine Learning Research per the arXiv comment field.

**T35. Deep operator network-accelerated spatiotemporal temperature field assessment of fin field-effect transistor arrays**
- Link: https://doi.org/10.1016/j.applthermaleng.2026.132498
- Authors: Mingeun Choi, Rinku Dutta, Priyabrata Saha, Mayur Singh, Saibal Mukhopadhyay, Suman Datta, Satish Kumar
- Peer reviewed: yes, Applied Thermal Engineering 304 (2026) 132498. Access: abstract only.
- Summary: a DeepONet is trained "to recursively map current temperature and power profiles to the temperature distribution at the next time step". About 2500x faster than the finite-volume solver; over 92% of nodal errors below 3 K. No rollout-stabilisation method is mentioned.
- Network: not found. Inputs -> outputs: current temperature field and power profile (one previous state) -> next-step temperature field, rolled out over a 3.5 ns transient.
- Task/data: simulated (FVM + TCAD).
- Surfaced by: D10 (OpenAlex title/abstract search: deeponet AND (autoregressive OR rollout OR "time-marching" OR "time stepping" OR recursive)).

**T36. An Advanced Neural Network Model for Accelerated Flow Field Computations (DONTF)**
- Link: https://doi.org/10.1080/10618562.2026.2634264
- Authors: Yuan Gao, Xin Wang
- Peer reviewed: yes, International Journal of Computational Fluid Dynamics 39, 213-238. Access: abstract only.
- Summary: DONTF (DeepONet-Transformer) "performs rolling predictions similar to conventional solvers, forecasting the next time step from current values"; a hybrid loop lets the network predict several steps, then hands back to the CFD solver. Effect reported qualitatively only.
- Network: DeepONet combined with a Transformer; where the Transformer sits is not found. Inputs -> outputs: current flow values -> next time step.
- Task/data: simulated CFD.
- Surfaced by: D10 (same OpenAlex search as T35).

**T37. Deep operator network enabled CFD framework for accelerating finite-rate stiff combustion chemistry (MLReactingFoam)**
- Link: https://doi.org/10.2139/ssrn.7462098
- Authors: Junhyoung Jo, Kyungrae Kang, Eric K. Mayhew, Jihyung Yoo, Tonghun Lee
- Peer reviewed: no (SSRN preprint, 2026). Access: abstract only (Crossref).
- Summary: a DeepONet replaces implicit chemistry integration inside a reacting-flow solver and adapts to the solver's adaptive time step. Mean temperature error at or below 3.63%; speed-ups 15.8x to 3937x.
- Network: not found. Inputs -> outputs: current thermochemical state per cell (+ time-step size, inferred) -> state after the chemistry sub-step; called every CFD step.
- Task/data: simulated.
- Surfaced by: D10 (same OpenAlex search as T35).

**T38. Exactly conservative physics-informed neural networks and deep operator networks for dynamical systems**
- Link: https://doi.org/10.1016/j.neunet.2024.106826
- Authors: Elsa Cardoso-Bihlo, Alexander Bihlo
- Peer reviewed: yes, Neural Networks (2024). Access: abstract only.
- Summary: a projection step maps the candidate solution of a PINN or physics-informed DeepONet onto the invariant manifold defined by a first integral of the ODE system; a structure-preserving alternative to rollout training tricks. Network, inputs, outputs: details not found. No measured data.
- Surfaced by: D10 (forward citation of Wang & Perdikaris).

**T39. Multifidelity domain decomposition-based physics-informed neural networks and operators for time-dependent problems**
- Link: https://arxiv.org/abs/2401.07888 ; https://doi.org/10.1515/9783111376776-006
- Authors: Alexander Heinlein, Amanda A. Howard, Damien Beecroft, Panos Stinis
- Peer reviewed: book chapter (De Gruyter 2025) per OpenAlex. Access: abstract only.
- Summary: multifidelity stacking with finite-basis domain decomposition in time (pendulum, two-frequency problem, Allen-Cahn); "can be extended to multifidelity physics-informed deep operator networks". Time-domain decomposition as an alternative to recursive rollout; architecture details not found.
- Surfaced by: D10 (forward citation of Wang & Perdikaris).

**T40. Transfer learning-based physics-informed DeepONets for the adaptive evolution of digital twin models for dynamic systems**
- Link: https://doi.org/10.1007/s11071-025-11158-4
- Authors: Andong Cong, Yuhong Jin, Zhenyong Lu, Qiang Gao, Xiangdong Ge, Zhonggang Li, Rongzhou Lin, Xinying Hu, Lei Hou
- Peer reviewed: yes, Nonlinear Dynamics 113(15), 19075-19102 (2025). Access: abstract only (institutional listing).
- Summary: a physics-informed DeepONet makes long-term predictions from initial conditions only; when the physical system changes it is fine-tuned by transfer learning on exchanged data.
- Network, inputs, outputs: PI-DeepONet taking initial conditions in the branch; the long-term mechanism (recursive short-interval propagation as in T1, which it cites) is not confirmed.
- Task/data: Duffing, Van der Pol, Lorenz; the "physical data" appear to be simulated (not confirmed).
- Surfaced by: D10 (forward citation of Wang & Perdikaris; web search on the exact title).

**T41. Some Best Practices in Operator Learning**
- Link: https://arxiv.org/abs/2412.06686
- Authors: Dustin Enyeart, Guang Lin
- Peer reviewed: not found (arXiv, Dec 2024). Access: full text + code (https://gitlab.com/dustin_lee/neural-operators).
- Summary: hyperparameter study for DeepONets, FNOs and Koopman autoencoders on time-dependent problems. The DeepONet is used one-shot (branch = initial condition, trunk = space-time point); only the Koopman autoencoder has a multi-step loss. For DeepONets, dropout reduced accuracy in every experiment (Lorenz error 6.999e-3 at rate 0 versus 3.363e-2 at rate 0.05); stochastic weight averaging helped; GELU was the best activation.
- Task/data: simulated (pendulum, Lorenz, Burgers, KdV).
- Surfaced by: D10 (arXiv API query all:deeponet AND (abs:"neural ODE" OR abs:"latent dynamics" OR abs:Koopman OR abs:SINDy OR abs:"latent space")).

**T42. Neural Deep Operator Networks representation of Coherent Ising Machine Dynamics** (low relevance)
- Link: https://openreview.net/forum?id=3W3Qo3arAG
- Authors: Arsalan Taassob, Davide Venturelli, Paul Aaron Lott
- Peer reviewed: workshop poster ("MLNCP Poster", 2023). Access: abstract only.
- Summary: a DeepONet learns the deterministic coupled-ODE dynamics of coherent Ising machines over many initial conditions and problem instances; simulated; no history input.
- Surfaced by: D12 (OpenReview API term "deeponet").

**T43. R_L_Line_Surrogate (window-chained physics-informed DeepONet; code only, no paper)**
- Link: https://github.com/KitTroller/R_L_Line_Surrogate
- Authors: not stated. Peer reviewed: no. Access: README.
- Summary: a physics-informed DeepONet surrogate of the R-L line of a grid-following converter, "built to be chained window by window like a step of an EMT solver". With a linear branch "the chained error over 0.5 s is 1.0e-5 pu (3 seeds), 94x better than the tanh branch".
- Network: unstacked DeepONet; "branch: [i0, dv(t_1..t_S)] -> 64-dimensional coefficients; trunk: [t, sin/cos Fourier features] -> 64-dimensional basis; output i(t) = their inner product"; MSE + physics residual.
- Inputs -> outputs: initial current plus the voltage series over a 12.5 ms window (125 samples) into the branch; time within the window into the trunk -> current over the window; windows chained through the end value (40 windows = 0.5 s).
- Task/data: simulated (closed-form solutions).
- Surfaced by: D12 (GitHub API query deeponet+recurrent).

**T44. AI models of unstable flow exhibit hallucination (DeepFingers)**
- Link: https://arxiv.org/abs/2604.20372
- Authors: Ramdhan Wibawa, Birendra Jha
- Peer reviewed: no (preprint, April 2026). Access: full text; no code.
- Summary: reports spurious features in DAE-LSTM and ViT surrogates for viscous fingering and proposes DeepFingers, which combines an FNO layer with a DeepONet-style branch-trunk fusion and U-FNO refinement to map one concentration field to the next. RMSE for mean concentration 0.0041 versus 0.115 (ViT) and 0.053 (DAE-LSTM).
- Network: branch = current field through one FNO layer + lifting to 64 channels; trunk = lifting of [viscosity ratio, next time index] to 64 channels; pointwise multiplication; two U-FNO layers and a projection. No recurrent or attention model.
- Inputs -> outputs: single current frame on a 64 x 128 grid (no history window) -> next frame, applied autoregressively.
- Task/data: simulated.
- Surfaced by: D15 (arXiv API abs:"deep operator network", all:"deep operator networks").

**T45. Neural-Network Chemical Emulator for First-Star Formation: Robust Iterative Predictions over a Wide Density Range**
- Link: https://arxiv.org/abs/2508.16114
- Authors: Sojun Ono, Kazuyuki Sugimura
- Peer reviewed: yes, The Astrophysical Journal 996, 9 (2026). Access: full text (first 100k characters); no code link seen.
- Summary: DeepONets emulate stiff thermochemical ODE integration. Sequence-relevant contribution: a fix for error accumulation under repeated application with short time steps, a timescale-based update rule that rescales the predicted change when the requested step is shorter than a characteristic timescale estimated by a separate network. Simple iteration drifted to 600 K against a 300 K reference; the timescale method stayed accurate.
- Network: one DeepONet per output variable per density region; branch and trunk each 10 layers x 128 ReLU; dot product plus bias; conservation enforced after each update.
- Inputs -> outputs: current state in the branch; log(1 + dt) in the trunk (variable step size) -> state after dt, used autoregressively.
- Task/data: simulated.
- Surfaced by: D15 (arXiv API all:deeponet).

**T46. Learning the Riccati solution operator for time-varying LQR via Deep Operator Networks** (low relevance)
- Link: https://arxiv.org/abs/2604.18507
- Authors: Jun Chen, Umberto Biccari, Junmin Wang
- Peer reviewed: no (preprint, April 2026). Access: full text (first 100k characters); no code.
- Summary / network: a DeepONet maps time-varying system matrices to the Riccati trajectory P(t), with error-propagation bounds; branch MLP [256,256,128] or larger, trunk MLP [128,128,128] or larger, GELU.
- Inputs -> outputs: coefficients of a truncated trigonometric expansion of the time-varying matrices (a parametric encoding, not raw samples) in the branch; t in the trunk -> matrix-valued P(t).
- Task/data: simulated.
- Surfaced by: D15 (arXiv API all:deeponet).

**T47. Deep Operator Networks for Surrogate Modeling of Cyclic Adsorption Processes with Varying Initial Conditions**
- Link: https://arxiv.org/abs/2601.09491
- Authors: Beatrice Ceccanti, Mattia Galanti, Ivo Roghair, Martin van Sint Annaland
- Peer reviewed: no (preprint, Jan 2026). Access: full text; no code.
- Summary: motivated by cyclic processes where each step starts from the previous step's end state, an unstacked DeepONet maps an initial concentration profile to the space-time solution (mean relative L2 0.17%). The chained step-to-step use is the motivation but is not evaluated, so error accumulation across cycles is unknown.
- Network: branch 6 x 200 SiLU; trunk 6 x 200 sine; latent 100; dot product then sigmoid.
- Inputs -> outputs: initial profile on 100 points; (x, t) -> concentration field.
- Task/data: simulated (10,000 profiles).
- Surfaced by: D15 (arXiv API all:deeponet).

**T48. Physics-Informed Surrogates for Temperature Prediction of Multi-Tracks in Laser Powder Bed Fusion**
- Link: https://arxiv.org/abs/2502.01820
- Authors: H. Safari, H. Wessels
- Peer reviewed: no (preprint, Feb 2025). Access: full text; no code.
- Summary: negative result for a single DeepONet over a sequence of tracks: a physics-informed enriched DeepONet trained on all orderings of three laser tracks loses to a chain of sequential PINNs in which each track's end temperature is the next track's initial condition (temperature MAPE 6.81% versus 2.49%; training 17 h versus 2 h).
- Network: trunk 5 x 64 on (x, y, z, t); branch 2 x 64; outputs combined by sum, difference and Hadamard product through a "root net"; sine activation.
- Inputs -> outputs: laser path sampled at m fixed time steps (a time-indexed input function, not the previous thermal history) -> temperature field.
- Task/data: physics-informed, simulated reference.
- Surfaced by: D15 (arXiv API all:deeponet).

**T49. Thermochemically Constrained Multiscale Laplace Neural Operator to Learn Stiff Chemical Kinetics** (DeepONet as the baseline step integrator)
- Link: https://arxiv.org/abs/2610.20643
- Authors: Dong Yang, Xiongbo Duan, Min Zhang, Yuqiang Li
- Peer reviewed: no (preprint, Oct 2026). Access: full text; no code.
- Summary: not a DeepONet variant: a Laplace neural operator replaces a DeepONet as the chemistry integrator inside reacting-flow solvers. Negative result for the DeepONet baseline: species error in 1-D flames 13.0% versus 2.3%; vorticity error in a 2-D jet 24.3% (multiscale DeepONet) versus 2.5%.
- DeepONet baseline: branch on the current thermochemical state, trunk on a local-time coordinate, inner product gives the species increment; applied repeatedly inside the flow solver (single step, no history).
- Task/data: simulated.
- Surfaced by: D15 (arXiv API all:deeponet).

**T50. Crack Path Prediction with Operator Learning using Discrete Particle System data Generation**
- Link: https://arxiv.org/abs/2506.01976
- Authors: Elham Kiyani, Venkatesh Ananchaperumal, Ahmad Peyvan, Mahendaran Uchimali, Gang Li, George Em Karniadakis
- Peer reviewed: no (preprint, v2 Sep 2025). Access: full text; no code.
- Summary: vanilla and Fusion DeepONets with time in the trunk predict time-evolving displacement fields for fracture. Errors rise sharply at crack onset and re-nucleation and keep growing, showing that time-as-trunk-input struggles with abrupt events.
- Network: vanilla 5 x 100 tanh, latent 200; Fusion 3 x 64 with each trunk hidden layer multiplied by cumulative branch features.
- Inputs -> outputs: two geometric scalars in the branch; (x, t) for 100 time steps in the trunk -> displacement field.
- Task/data: simulated (40-51 samples per case).
- Surfaced by: D15 (arXiv API all:deeponet and related queries).

**T51. Data-driven Closure Strategies for Parametrized Reduced Order Models via Deep Operator Networks**
- Link: https://arxiv.org/abs/2505.17305
- Authors: Anna Ivagnes, Giovanni Stabile, Gianluigi Rozza
- Peer reviewed: no (preprint, May 2025). Access: full text (first 100k characters); no code.
- Summary: a modified MIONet supplies closure terms inside the Newton iterations of a POD-Galerkin ROM at every time step, so the operator network is called recurrently by a classical integrator rather than seeing a history; some negative gains for under-resolved cases.
- Network: separate sub-networks for reduced velocity coefficients, eddy-viscosity coefficients and parameters; outputs concatenated and passed through a reduction network (instead of a tensor product).
- Inputs -> outputs: current reduced coefficients (no history) and [t_n, physical parameters] -> correction terms.
- Task/data: simulated (OpenFOAM).
- Surfaced by: D15 (arXiv API abs:"deep operator network").

### 8. Latent-space dynamics

See also: R9 (latent autoregressive DeepONets with recurrent branches), T9 (latent React-DeepONet), C5 (POD coefficients of internal variables).

**L1. Learning two-phase microstructure evolution using neural operators and autoencoder architectures**
- Link: https://arxiv.org/abs/2204.07230 ; DOI 10.1038/s41524-022-00876-7
- Authors: Vivek Oommen, Khemraj Shukla, Somdatta Goswami, Remi Dingreville, George Em Karniadakis
- Peer reviewed: D6: npj Computational Materials, Sep 2022; D3: venue not found in the sources read. Access: full text (D3); abstract only (D6). Code on request.
- Summary: convolutional autoencoder + DeepONet in latent space. The branch takes a long fixed history of latent frames treated as channels; the trunk takes the target time. A hybrid loop alternates the phase-field solver (10 frames) and the DeepONet (next 10 frames).
- Network: latent 196; branch = 3 conv layers (32 filters) + dense 1960; trunk = 2 x 100 + 1960; sine activation.
- Inputs -> outputs: latent states of 80 past frames (80 x 14 x 14); scalar t -> latent vector at t -> decoder -> 128 x 128 microstructure.
- Task/data: forecasting/acceleration; simulated (MEMPHIS). Forecast of frames 90-99 with under 6% error; 29% speed-up.
- Surfaced by: D3, D6.

**L2. Learning in latent spaces improves the predictive accuracy of deep neural operators (L-DeepONet)**
- Link: https://arxiv.org/abs/2304.07599
- Authors: Katiana Kontolati, Somdatta Goswami, George Em Karniadakis, Michael D. Shields
- Peer reviewed: D6: Nature Communications 2024 (DOI suffix seen on a reviewer-file URL; published title [background, not re-verified]); D3: venue not found. Access: full text + code (https://github.com/katiana22/latent-deeponet) in D3; abstract + code in D6.
- Summary: autoencoder first, then DeepONet on latent data. Time is a trunk coordinate; no autoregression and no time extrapolation tested.
- Inputs -> outputs: latent of the input field (CNN branch); time -> latent output, decoded. Simulated.
- Surfaced by: D3 (seed), D6; snippet in D7.

**L3. A Neural Operator Emulator for Coastal and Riverine Shallow Water Dynamics (MITONet)**
- Link: https://arxiv.org/abs/2502.14782 ; DOI 10.1029/2025JH000697
- Authors: Peter Rivera-Casillas, Sourav Dutta, Shukai Cai, Mark Loveland, Kamaljyoti Nath, Khemraj Shukla, Corey Trahan, Jonghyun Lee, Matthew Farthing, Clint Dawson
- Peer reviewed: yes, JGR: Machine Learning and Computation 3 (2026) e2025JH000697. Access: full text (first part); code not found.
- Summary: autoregressive latent MIONet. Per-variable autoencoders compress mesh fields; branches take the latent initial state, the future boundary-condition window and a friction parameter; the trunk takes lead time.
- Network: low-rank MIONet (Hadamard product + bias) with extra gated branch/trunk encoders; latent sizes 60-96; 0.6-3.5M parameters.
- Inputs -> outputs: one past state (latent); boundary conditions at the next tau = 5 or 10 steps; scalar friction; lead time -> latent states at tau future steps, last one re-fed.
- Task/data: emulator for tides/rivers; simulated ADCIRC/AdH output (Red River boundary data derived from USGS gauge observations). 175-day rollout with RMSE rising 3-9% relative to a 5-day rollout; mean RMSE for depth 0.28 versus 3.68 (MIONet) and 4.35 (DeepONet).
- Surfaced by: D3, D5.

**L4. Deep Neural ODE Operator Networks for PDEs (NODE-ONet)**
- Link: https://arxiv.org/abs/2510.15651
- Authors: Ziqian Li, Kang Liu, Yongcun Song, Hangrui Yue, Enrique Zuazua
- Peer reviewed: D3 records a preprint; D1 (search-snippet level) lists Math. Models Methods Appl. Sci. 36(8), 1739-1782, 2026. Access: full text (first part) + code (https://github.com/DCN-FAU-AvH/NODE-ONet) in D3.
- Summary: encoder (sensor values) -> physics-encoded neural ODE for latent coefficients -> decoder as a sum of spatial basis functions times time-dependent coefficients (a trunk-like basis). D1 judged it outside the branch-trunk family because it does not use that terminology; D3 included it as DeepONet-like.
- Inputs -> outputs: input functions at sensors, initial condition, parameters; (t, x) -> solution; latent size 50, explicit Euler. Simulated.
- Surfaced by: D3; noted in D1.

**L5. Physics-Informed Latent Neural Operator (PI-Latent-NO)**
- Link: https://arxiv.org/abs/2501.08428
- Authors: Sharmila Karumuri, Lori Graham-Brady, Somdatta Goswami
- Peer reviewed: CMAME per Semantic Scholar (unconfirmed); journal not named in the text read.
- Access: full text (v3), upgraded in round three by D14 from abstract only; code location stated (github.com/Centrum-IntelliPhysics/Physics-Informed-Latent-DeepONet, "released upon publication").
- Summary / network: two DeepONets trained end to end (latent encoder and reconstruction decoder) with PDE residuals; time and space enter through trunks; no autoregressive rollout described; latent sizes 9 (1D cases), 16 (stove burner), 60 (2D Burgers).
- Inputs -> outputs: input function; (t, x) -> latent field -> reconstructed solution.
- Task/data: PDE surrogate; simulated (1,500 functions, 1,000 / 500, for the 1D problems). With no labelled data: 1D diffusion-reaction relative L2 0.006, stove burner 0.012; training time 1,945 s versus 6,009 s for the baseline.
- Surfaced by: D3; title-only in D6, D7; D14 (full-text upgrade).

L6 (PI-SONet, arXiv 2605.14332) was removed from the catalogue in round three: the full text read by D14 shows it is not a DeepONet variant. It is listed in the excluded section. The ID L6 is retired and not reused.

**L7. Temporal prediction of parameters in nuclear thermal propulsion reactors via latent space nonlinear operator learning**
- Link: https://doi.org/10.3724/j.0253-3219.2026.hjs.49.250155 ; PDF https://www.sciengine.com/doi/pdf/A8DCC136BEFD4B3E9F088F3A5396C818
- Authors: Yiling Zeng, Junyu Mo, Wei Li, Zijing Liu, Pengcheng Zhao
- Peer reviewed: yes, Nuclear Techniques (He Jishu), 2026.
- Access: partial. D14 obtained the open PDF in round three, but the body is in Chinese and only the English abstract and numeric fragments were read.
- Summary: encode-operator-decode: an autoencoder compresses temperature fields of 230,000 to 1.8 million dimensions, "an improved DeepONet" learns the evolution in latent space, and a physics-constrained decoder reconstructs. In 40 s iterative prediction the fuel-region temperature error is below 1% and coolant error below 0.5%; in 100 s "long-step" prediction the maximum relative error stays under 0.5%. Fragments indicate a latent dimension of 100. Branch input layout and lookback: not found.
- Task/data: simulated (OpenFOAM).
- Surfaced by: D8, D9; D14 (partial upgrade).

**L8. RHYME-XT: A Neural Operator for Spatiotemporal Control Systems**
- Link: https://arxiv.org/abs/2603.17867
- Authors: Marijn Ruiter, Miguel Aguiar, Jake Rap, Karl Henrik Johansson, Amritam Das
- Peer reviewed: no (preprint, March 2026; "submitted to IEEE L-CSS and CDC 2026"). Access: full text + code (https://github.com/Marijn-dev/RHYME-XT).
- Summary: explicitly DeepONet-inspired (the design "bears semblance to the sub-net structure introduced in the Deep Operator Network"; DeepONet is the baseline). A learned spatial basis plays the trunk role; the coefficient network is a learned flow map of the Galerkin-projected ODE, implemented with an LSTM driven by the projected input sequence. Trained on [0, 50] and evaluated to T = 250.
- Network: spatial basis = FNN on random Fourier features of x (4 layers x 100 tanh) giving r = 50 basis values, pre-trained against truncated POD with an orthonormality penalty. Flow map = encoder FNN (2 x 500) mapping the projected initial state to the LSTM initial state, an LSTM with 250 hidden units stepping through the projected piecewise-constant inputs, linear interpolation between the last two hidden states for continuous time, decoder FNN (3 x 250) giving coefficients a(t). Combination: element-wise product of a(t) and the basis passed through a small FNN (not a plain dot product).
- Inputs: initial condition u0(x) and exogenous input f(x, t), both projected onto the learned basis; the LSTM receives the whole projected input sequence up to the query time (variable length), not a fixed window of past states.
- Outputs: u(x, t) at arbitrary space-time points (continuous time; no feedback of its own predictions).
- Task/data: simulated neural-field integro-differential equation (1,000 trajectories). Relative L2 0.1284 versus 0.7115 for a DeepONet baseline with 700 modes; extrapolation error 0.1415 at T = 100 and 0.1546 at T = 250.
- Surfaced by: D10 (forward citation of Wang & Perdikaris via OpenAlex).

**L9. Time Extrapolation with Graph Convolutional Autoencoder and Tensor Train Decomposition (MF-TTOI-DeepONet)**
- Link: https://arxiv.org/abs/2511.23037
- Authors: Yuanhong Chen, Federico Pichi, Zhen Gao, Gianluigi Rozza
- Peer reviewed: no (preprint, Nov 2025). Access: full text (first ~100,000 characters; baseline comparison tables not read); no code link.
- Summary: snapshots are factorised by tensor-train decomposition into parametric, spatial and temporal cores; operator inference fits a low-order polynomial ODE to the temporal core so the model can be integrated beyond the training window; a DeepONet-style branch corrects the parametric coefficients in a two-stage multi-fidelity scheme. No neural sequence model.
- Network: trunk = fixed product of the spatial core and the time-evolved temporal core; branch = feed-forward network on the parameter and a low-fidelity coefficient from a graph-convolutional-autoencoder ROM. Layer sizes not stated.
- Inputs -> outputs: parameter and time (no history of states; the history is encoded in the fitted latent ODE) -> full-order field on an unstructured mesh.
- Task/data: simulated (FEniCS / RBniCS); e.g. heat conduction trained on t in [0, 1] and tested to 3; cylinder flow [0, 4.49] to 6. Relative errors of order 1e-3 for heat conduction; maximum mean relative error about 4e-2 for one Navier-Stokes case.
- Surfaced by: D10 (arXiv API query for DeepONet + reduced-order / autoencoder / latent dynamics).

**L10. Tensor decomposition-based neural operator with dynamic mode decomposition for parameterized time-dependent problems (TDMD-DeepONet)**
- Link: https://doi.org/10.1016/j.jcp.2025.113996
- Authors: Yuanhong Chen, Yifan Lin, Xiang Sun, Chunxin Yuan, Zhen Gao
- Peer reviewed: yes, Journal of Computational Physics 533 (2025) 113996. Access: abstract only (library-catalogue snippet; record verified at Crossref).
- Summary: targets the failure of data-driven operators outside the training time interval. Tensor-train cores; dynamic mode decomposition models the evolution of the time core; a DeepONet-style branch takes the parameters and is merged with a trunk built from the cores. Reports better time extrapolation than a standard DeepONet. The nearest verified thing to a "Koopman + DeepONet" paper, although framed as DMD.
- Inputs, outputs, sizes, data: not found beyond the above.
- Surfaced by: D10 (forward citation of DeepM&Mnet, OpenAlex cites:W3137240924; web search on the exact title).

**L11. Neural Operator-Based Surrogate Model for CFD: Helical Coil Steam Generator in Small Modular Reactor (multi-scale L-DeepONet)**
- Link: https://arxiv.org/abs/2605.30277
- Authors: Minseo Lee, Seongmin Oh, Chaehyeon Song, Bumjin Cho, Shilaj Baral, Sangam Khanal, Minseop Song, Joongoo Jeon
- Peer reviewed: no (preprint, May 2026). Access: full text (first ~100,000 characters; error tables and layer sizes not read); no code link.
- Summary: L-DeepONet follow-up for transient CFD: autoencoders compress velocity-difference fields and a latent DeepONet maps the initial latent state and time to the latent state at that time. Without a multi-scale trunk the model predicts only the time-averaged mean flow; with it, periodic vortex streets are reproduced.
- Network: branch = latent code of the initial field; trunk = time through parallel sub-trunks with scaled inputs (t, 10t, ..., 500t); target is the difference field u(t) - u0. No recursion, no sequence model.
- Inputs -> outputs: one initial snapshot (no history); time -> field at any queried time within the training horizon.
- Task/data: simulated (ANSYS Fluent 2D transient, 5,000 snapshots).
- Surfaced by: D10 (arXiv API query for DeepONet + reduced-order / autoencoder; L-DeepONet follow-ups).
- Also surfaced by D15 (arXiv API queries all:deeponet, abs:"deep operator network", all:"deep operator networks"), which adds that FNO and multi-scale FNO reproduce only the time-averaged mean flow although their global L2 error is lower, because the mean flow dominates the metric; data are 50 inlet velocities x 100 snapshots.

**L12. Encoding multiphase dynamics to predict spatiotemporal evolution via latent-space operators (MultiOKAN)**
- Link: https://doi.org/10.1038/s44488-026-00005-z ; preprint https://doi.org/10.21203/rs.3.rs-7733480/v1 ; code record https://doi.org/10.5281/zenodo.20271941
- Authors: Hongyuan Men, Yixuan Mao, Vito L. Tagarielli, Francesco Montomoli, Hongwei Liu, Xinliang Li, Menglan Duan
- Peer reviewed: yes, Communications AI & Computing 1, article 4 (2026) per Crossref. Access: abstract only (the earlier report listed only the code record as an unread lead; upgraded by D10).
- Summary: two-stage training: a Kolmogorov-Arnold autoencoder for spatial reduction, then a latent-space operator network for "initial-to-future dynamics". A search snippet of the supplement says the operator "maps the initial latent state and time to the future latent state" and that the supplement contains a DeepOKAN section; branch/trunk details not confirmed. Appears one-shot with time as an input (snippet level).
- Inputs -> outputs: initial volume-fraction field (one snapshot) -> future fields.
- Task/data: simulated multiphase cases.
- Surfaced by: D9 (code record lead); D10 (forward citation of L-DeepONet, OpenAlex cites:W4399675984; web search "MultiOKAN").

**L13. Physics-augmented learning in latent space via Operator Autoencoder for dynamic system response prediction (F-OAE)**
- Link: https://doi.org/10.21203/rs.3.rs-8704305/v1
- Authors: Xuandong Lu, Yongming Liu
- Peer reviewed: no (Research Square preprint, Feb 2026). Access: abstract only.
- Summary: a DeepONet used as a self-supervised "operator autoencoder": snapshots give latent coefficients (branch role) and a Fourier-enhanced network gives truncated basis functions (trunk role), combined analytically so physics constraints can be imposed in latent modelling. The latent time-advance model is not found in the abstract. Related title-only records by the same authors are listed under leads.
- Task/data: four dynamic-system simulation datasets.
- Surfaced by: D10 (OpenAlex title/abstract search: deeponet AND (koopman OR sindy OR "neural ode" OR "latent dynamics" OR "latent space"); forward citation of L-DeepONet).

**L14. Real-time Thermal Runaway Prognosis of a Lithium-ion Battery via Physics-informed Latent Ensemble DeepONet with Segmented Data (PILE-DeepONet)**
- Link: https://doi.org/10.36001/phmconf.2025.v17i1.4332 ; PDF https://papers.phmsociety.org/index.php/phmconf/article/download/4332/phmc_25_4332 ; journal follow-up https://doi.org/10.1016/j.etran.2026.100575 (still title only)
- Authors: Jinho Jeong, Eunji Kwak, Jun-Hyeong Kim, Ki-Yong Oh
- Peer reviewed: yes (conference), Annual Conference of the PHM Society 17(1), Oct 2025.
- Access: full text of the 6-page conference paper (D11); D10 had read the abstract only, and the D11 full-text read is used here. Code: not found.
- Summary: a two-stage physics-informed DeepONet predicts internal temperature, equivalent chemical concentration, gas formation and pressure 900 s ahead from currently monitored surface temperatures and environmental conditions, so that cooling can be triggered before the thermal-runaway peak.
- Network: the first neural operator is a latent feature extractor working on temporal segments; its latent features are concatenated with the original inputs in a second, predictive neural operator ("latent ensemble" over time segments, not a Bayesian ensemble). Trunk networks are separated by variable, with the Stan activation, neural-tangent-kernel adaptive loss weights and input encoders (modified-DeepONet lineage, A25). No recurrent or attention module. Layer sizes not found.
- Inputs: the prior surface-temperature response during the heating period plus environmental conditions; exact history length, sampling and segmentation not found. Trunk: time and radial position (31 radial nodes).
- Outputs: internal temperature field, concentration, gas mass and pressure over the future interval.
- Task/data: prognosis. Training on synthetic COMSOL FEM data (84 training, 10 validation, 11 in-distribution and 36 out-of-distribution test scenarios); one real thermal-runaway experiment supplies a measured surface temperature as input and measured surface temperature and pressure for comparison. Agreement with the experiment is qualitative (figures only; no error table).
- Related earlier records by the same group, verified but not read: https://doi.org/10.1016/j.etran.2024.100337 and https://doi.org/10.36001/phmap.2023.v4i1.3755.
- Surfaced by: D8, D9 (journal title-only lead); D10 (web search on Koopman / PI-KDeepONet battery thermal field); D11 (OpenAlex battery query; PHM Society page fetched).

### 9. Recurrent or state-space model placed after (or around) the operator

**P1. Neural Operator Learning for Long-Time Integration in Dynamical Systems with Recurrent Neural Networks**
- Link: https://arxiv.org/abs/2303.02243
- Authors: Katarzyna Michałowska, Somdatta Goswami, George Em Karniadakis, Signe Riemer-Sørensen
- Peer reviewed: IJCNN 2024 (D8 OpenAlex; D4 had it only "from memory"); D1, D3, D7: venue not found. Access: full text; code not found.
- Summary: the recurrent net is placed after the operator: DeepONet (or FNO) maps the initial condition to the solution on a time grid and an RNN/GRU/LSTM post-processes that output as a sequence. Extrapolation chains 50-step blocks. Two-step training gives little benefit in extrapolation; only joint training helps (relative L2 0.0275 versus 0.0604 for DeepONet). The authors call the approach "still in its infancy".
- Network: branch FNN (50 -> 150, 250, 450, 380, 320 -> 300), trunk FNN to 300; recurrent layers of size 200 and 50 (notes differ slightly on the recurrent sizes).
- Inputs -> outputs: initial condition at 50 points; (x, t); no history input -> 200 steps x 50 points.
- Task/data: long-time integration; simulated KdV (5,000 initial conditions).
- Surfaced by: D1, D3, D4, D7; D8 seed.

**P2. DON-LSTM: Multi-Resolution Learning with DeepONets and Long Short-Term Memory Neural Networks**
- Link: https://arxiv.org/abs/2310.02491 ; DOI 10.1016/j.neucom.2025.131154
- Authors: Katarzyna Michałowska, Somdatta Goswami, George Em Karniadakis, Signe Riemer-Sørensen
- Peer reviewed: D6: Neurocomputing 653, 2025 (per a SINTEF record); D1, D3, D4: venue not found; D7: Neurocomputing not confirmed on a publisher page. Access: full text + code (https://github.com/katarzynamichalowska/DON_LSTM) in D3 and D7; abstract only in D1, D4, D6.
- Summary: DeepONet output reshaped to a time sequence and passed to an LSTM (200 units) + dense layer. Three-stage training: DeepONet on low-resolution data, LSTM on high-resolution data with the DeepONet frozen, then joint fine-tuning. Without low-resolution pre-training data the hybrid did not consistently beat vanilla models.
- Inputs -> outputs: initial condition; (x, t) -> full trajectory at high time resolution.
- Task/data: KdV, BBM, Cahn-Hilliard, Burgers; simulated.
- Surfaced by: D1 (citation in P1), D3, D4, D6, D7.
- Round-three addition (D12, OpenReview record https://openreview.net/forum?id=nZ7rpEp6wj): the paper was submitted to ICLR 2024 under the title "Multi-Resolution Learning with DeepONets and Long Short-Term Memory Neural Networks" and rejected (ratings 3, 5 and 6; the meta-review cites "strong concerns about the extent of performance improvement"). Reviewer criticisms: "The proposed model completely lacks novelty. It is simply a combination of DeepONets ... and the most prominent RNN architecture LSTM"; the multi-resolution approach "is not tested during inference"; "DON-LSTM trained on high resolution data only doesn't perform better compared to other benchmarks"; "the stability of the learned operator over a long prediction sequence is not demonstrated". In rebuttal the authors added transformer and FNO baselines; low-resolution data were obtained by downsampling by a factor of 5 in time. The repository is also listed as https://github.com/katarzynamichalowska/don-lstm. The later Neurocomputing 2025 publication recorded by D6 stands (not confirmed on a publisher page).

**P3. Bridging scales in multiscale bubble growth dynamics with correlated fluctuations using neural operator learning**
- Link: https://arxiv.org/abs/2403.13299
- Authors: Minglei Lu, Chensen Lin, Martin Maxey, George Karniadakis, Zhen Li
- Peer reviewed: no journal stated (arXiv v1).
- Access: full text, upgraded in round three by D14 from abstract only. Code: not found.
- Summary: a DeepONet predicts the mean bubble-radius evolution and a separate LSTM driven by white noise generates correlated fluctuations. The LSTM models noise memory, not the input history.
- Network: branch and trunk feed-forward with tanh (depth and width not given); product of branch and trunk outputs. LSTM: multi-layer, white-noise input, dense output. The reader noted an inconsistency: the introduction says the LSTM is integrated "into the branch net", but the method section presents it as a separate network.
- Inputs: branch = external pressure sequence (Gaussian random process); trunk = time vector and initial radius; LSTM = white noise. No lookback stated.
- Outputs: mean R(t) plus a stochastic fluctuation trajectory.
- Task/data: simulated (500 Rayleigh-Plesset cases and 500 particle-simulation cases). Mean-prediction accuracy "over 99%"; fluctuation results qualitative only. No baselines.
- Predecessor: "Operator learning for predicting multiscale bubble growth dynamics" (https://arxiv.org/abs/2012.12816; J. Chem. Phys., DOI 10.1063/5.0041203), a plain DeepONet without rollout; a search summary says DeepONet and LSTM were comparable with ample data and DeepONet better with sparse data (not re-read).
- Surfaced by: D3; predecessor also a lead in D1 and D5; D14 (full-text upgrade).

**P4. DeepOMamba: State-space model for spatio-temporal PDE neural operator learning**
- Link: https://doi.org/10.1016/j.jcp.2025.114272
- Authors: Zheyuan Hu, Qianying Cao, Kenji Kawaguchi, George Em Karniadakis
- Peer reviewed: yes, Journal of Computational Physics 540 (2025) 114272. Access: abstract only (search snippet); no arXiv version found.
- Summary: compares combinations of neural-operator structures (DeepONet variants and others) with time models (RNN, Transformer, Mamba) and reports DeepONet + Mamba as best in cost and accuracy. Network, inputs, outputs: not found.
- Surfaced by: D3; confirmed by D8.

**P5. Hybrid state-space and attention neural operators for nonlinear structural dynamics under environmental loading (DeepOJamba)**
- Link: https://arxiv.org/abs/2611.29334
- Authors: Anastasios Stamou, Rui Teixeira, Maria Nogal, Michalis Fragiadakis
- Peer reviewed: no (preprint, Nov 2026). Access: full text (first part).
- Summary: a sequence-to-sequence operator (6 Mamba + 2 attention blocks) in the DeepOMamba line that explicitly has no trunk; included as DeepONet-inspired only by lineage. Long records are generated by chaining 4096-step windows through the predicted end state; closed-loop error roughly doubles (0.136 -> 0.271).
- Inputs -> outputs: per-step token = CNN-encoded wind field + 42 forcing channels + 13-channel start state -> 8 load channels + 13 state channels + rotor phase. Simulated (OpenFAST).
- Surfaced by: D3; record confirmed by D8.

**P6. Pseudo-DeepONet: Explicit Neural Operators for PDE Dynamics**
- Link: https://openreview.net/forum?id=317ky0eV1E
- Authors: Hamidreza Hashempoor, Aishwarya Venkataramanan, Lluís Pastor-Pérez, Steffen Staab
- Peer reviewed: no. ICLR 2027 submission, withdrawn. No arXiv version found. Access: abstract only.
- Summary: an "explicit" operator that separates spatial representation from temporal evolution in a latent space, with an error analysis claiming smaller approximation error than "implicit" formulations. Among recurrent state-space temporal backbones, a linear oscillatory core (LinOSS) performs best.
- Network: encoder -> latent state; recurrent state-space model evolves the latent state; decoder maps back to the field. How far the branch-trunk product is retained is not stated in the abstract.
- Inputs -> outputs: PDE state snapshots -> future states by latent recurrent rollout (details not in the abstract).
- Task/data: seven simulated PDE benchmarks plus "the large-scale reanalysis dataset ERA5".
- Surfaced by: D12 (OpenReview API term "deeponet").

### 10. Uncertainty-aware variants

See also: V1 (replica-exchange SGLD on an LSTM-MIONet), A4 (quantile heads + conformal), V5 and V7 (latent-variable set operators), F3 (MC dropout), F4 (probabilistic dengue forecasts), R6 (sensor-outage test).

**U1. DeepONet-Grid-UQ: A Trustworthy Deep Operator Framework for Predicting the Power Grid's Post-Fault Trajectories**
- Link: https://arxiv.org/abs/2202.07176
- Authors: Christian Moya, Shiqi Zhang, Meng Yue, Guang Lin
- Peer reviewed: Neurocomputing 2023 (D8 OpenAlex; D6 [background, not re-verified]); D3, D4, D5: venue not found. Access: full text (D3, D5); abstract only (D4, D6). No code URL.
- Summary: the branch reads the observed fault-on voltage trajectory, the trunk a future time; the output is the post-fault trajectory, queried directly without rollout. Two UQ variants: Bayesian (stochastic-gradient Hamiltonian Monte Carlo) and Prob-DeepONet (mean and log-std heads, Gaussian negative log-likelihood), giving 95% intervals with about 93-94% coverage.
- Network: modified fully-connected branch and trunk with sinusoidal activation; widths not found.
- Inputs -> outputs: voltage on [0, 2 s] at 200 sensors (flattened); time in (2, 9] s -> voltage (mean + std) at the queried time.
- Task/data: trajectory forecasting; simulated (16-machine 68-bus system; 2,000 trajectories); PMU data only as motivation.
- Surfaced by: D3, D4, D5 (seed + power-grid query), D6; D8 seed.

**U2. B-DeepONet: An enhanced Bayesian DeepONet for solving noisy parametric PDEs using accelerated replica exchange SGLD**
- Link: https://arxiv.org/abs/2111.02484
- Authors: Guang Lin, Christian Moya, Zecheng Zhang
- Peer reviewed: D6: Journal of Computational Physics 2023; D3 recorded it as a preprint. Access: abstract only.
- Summary: Bayesian DeepONet trained with replica-exchange Langevin diffusion for noisy training data; standard architecture, the change is posterior sampling. No time stepping. Simulated with noise.
- Surfaced by: D3 (seed check), D6.

**U3. Scalable Uncertainty Quantification for Deep Operator Networks using Randomized Priors (UQDeepONet)**
- Link: https://arxiv.org/abs/2203.03048
- Authors: Yibo Yang, Georgios Kissas, Paris Perdikaris
- Peer reviewed: yes, CMAME 2022. Access: abstract only.
- Summary / network: ensembles of DeepONets, each a trainable DeepONet plus a fixed random-prior DeepONet; predictive mean/variance across members. Inputs/outputs standard; data: not read.
- Surfaced by: D6.

**U4. Conformalized-DeepONet: A Distribution-Free Framework for Uncertainty Quantification in Deep Operator Networks**
- Link: https://arxiv.org/abs/2402.15406
- Authors: Christian Moya, Amirhossein Mollaali, Zecheng Zhang, Lu Lu, Guang Lin
- Peer reviewed: yes (Physica D 2024, journal name inferred from the ScienceDirect PII). Access: abstract only.
- Summary: split conformal prediction on top of Bayesian and probabilistic DeepONets, and a Quantile-DeepONet, for prediction intervals with coverage guarantees. Head structure not re-read. ODE/PDE examples.
- Surfaced by: D6.

**U5. Distribution-Free Uncertainty-Aware Virtual Sensing via Conformalized Neural Operators**
- Link: https://arxiv.org/abs/2507.11574
- Authors: Kazuma Kobayashi, Shailesh Garg, Farid Ahmed, Souvik Chakraborty, Syed Bahauddin Alam
- Peer reviewed: no venue named (preprint, July 2025). Access: full text (D1); snippet (D4, D6). Code promised "upon acceptance".
- Summary: Sequential DeepONet + Monte-Carlo dropout + split conformal prediction for calibrated 95% intervals in field reconstruction from sparse sensor time series.
- Network: branch = 4-layer GRU, 256 hidden, layer norm (an appendix says LSTM for one case: internal inconsistency); trunk = FNN on 2D coordinates with dropout 0.1; 256-d inner product + bias.
- Inputs -> outputs: lid velocity history 90 x 1; displacement history 101 x 1; or a 7-day window of 12 neutron-monitor count rates (7 x 12) -> full field at a single time (up to 65,341 grid points).
- Task/data: virtual sensing with UQ; real neutron-monitor inputs with model-computed dose targets (PARMA/PHITS) in one case; two cases simulated. Relative L2 about 4.91%, 3.56%, 3.94%; average coverage 98.6-99.7%.
- Surfaced by: D1 (query "deep operator network gated recurrent unit OR LSTM branch net novel architecture 2025 2026").

**U6. Reliable extrapolation of deep neural operators informed by physics or sparse observations**
- Link: https://arxiv.org/abs/2212.06347
- Authors: Min Zhu, Handi Zhang, Anran Jiao, George Em Karniadakis, Lu Lu
- Peer reviewed: yes, CMAME 412, 2023. Access: abstract only.
- Summary: quantifies extrapolation by the 2-Wasserstein distance between function spaces; five methods for safe extrapolation using the governing PDE or sparse new observations (fine-tuning or multifidelity learning). Network standard.
- Surfaced by: D6.

**U7. Active operator learning with predictive uncertainty quantification for partial differential equations**
- Link: https://arxiv.org/abs/2503.03178
- Authors: Nick Winovich, Mitchell Daneker, Lu Lu, Guang Lin
- Peer reviewed: Journal of Computational Physics (stated in the text read).
- Access: full text, upgraded in round three by D14 from a search snippet. Code: not found in the portion read.
- Summary / network: one DeepONet whose branch and trunk final layers split into a mean path and a log-standard-deviation path (two inner products), trained with Gaussian negative log-likelihood; the predictive uncertainty drives active learning.
- Inputs -> outputs: standard PDE input functions (no temporal history input) -> mean and standard deviation at the query.
- Task/data: simulated. Relative L2 about 2.9e-3 (Poisson) and 9.6e-3 (diffusion-reaction); R2 0.977 for predicted standard deviations.
- Surfaced by: D6; D14 (full-text upgrade).

**U8. DeepONet Based Uncertainty Quantification for Power System Dynamics with Stochastic Loads**
- Link: https://ieeexplore.ieee.org/document/10252937 ; https://doi.org/10.1109/pesgm52003.2023.10252937
- Authors: Ketian Ye, Junbo Zhao, Xiaodong Liu, Christian Moya, Guang Lin
- Peer reviewed: yes (conference), 2023 IEEE Power & Energy Society General Meeting (PESGM), 16-20 July 2023, Orlando.
- Access: full text (IEEE Xplore HTML, all five sections), upgraded in round four by D18 from abstract only. Tables I-III read from screenshots of the table images (could contain misread digits). Code: not found.
- Summary: **not a history-input model**. A plain DeepONet (fully connected branch and trunk, dot product plus bias) learns the map from a stochastic load trajectory (Ornstein-Uhlenbeck process) over [0, T] to generator rotor-angle trajectories after a fault; dropout is used to "tackle stochastic loads", and the mean and variance of trajectories are estimated from the surrogate instead of Monte Carlo simulation. The branch gets the whole exogenous load trajectory over the simulation interval (a full input function), not a window of past measurements, and nothing is forecast beyond the input interval ([IEEE Xplore](https://ieeexplore.ieee.org/document/10252937)).
- Network: branch = 3 hidden layers with 40, 100 and 40 neurons; trunk = 3 hidden layers of 20, 40 and 20 neurons; output = sum_k b_k p_k(t) + b_0. Dropout (rate not stated). No recurrent, convolutional or attention component.
- Inputs: branch = the load function "discretized using m sensors" in [0, T]; input dimension 19 (number of loads, 39-bus) or 104 (179-bus); how the load-count dimension and the time sensors are flattened is not made clear. Trunk = time t.
- Outputs: rotor angles (9 relative angles for the 39-bus system) at the queried time over the full 5 s simulation; one shot, not autoregressive.
- Task/data: uncertainty quantification; simulated (IEEE 39-bus, 300 training trajectories; WECC 179-bus, 500 trajectories). Reference = Monte Carlo with 10^4 runs; baselines quasi-Monte Carlo and Gaussian processes; no neural baselines. Results (read from table images; MAPE of trajectories / mean / variance, CPU time): 39-bus: GP 5.13% / 13.65% / 40.91%, 47.31 s; DeepONet 1.38% / 0.68% / 3.81%, 50.50 s; quasi-MC - / 0.45% / 5.73%, 1087.35 s. 179-bus: GP 4.97 / 7.59 / 51.70, 240.85 s; DeepONet 1.51 / 0.81 / 4.09, 69.22 s; quasi-MC - / 0.56 / 6.21, 8125.42 s.
- Surfaced by: D8, D9; D18 (browser pass, URL opened https://doi.org/10.1109/pesgm52003.2023.10252937).

### 11. Real-data forecasting applications and comparisons not homed above

Real-data entries homed elsewhere: A2 (gas turbine), A8 (MIMIC-III blood pressure), A30 (battery-pack laboratory data), C17 (heating-plant data), A3 (finance), A10 (AUV sea trials), A11/A12/A14 (tank experiments), A16 (battery), C2 (building HVAC), C8 (hysteresis loops), H2 (DAS), H3 and H6 (METR-LA), H4 (riser strain), M3 (E-OBS, NCEP/NCAR), M11 (MIMONet), M13 (diesel engine, real inputs), M16 (cooling plant), A27 (dredging vessel sensors), A28 (fatigue tests), C27 (composite cure validation), T23 (battery stacks), L14 (one thermal-runaway experiment), R6/R7/U5 (neutron monitors), R11 (ERA5), R12 (stocks), R18 (3W), V1 (Ausgrid PV).

**F1. Global 4D Ionospheric STEC Prediction based on DeepONet for GNSS Rays (DeepONet-STEC)**
- Link: https://arxiv.org/abs/2404.15284
- Authors: Dijia Cai, Zenghui Shi, Haiyang Fu, Huan Liu, Hongyi Qian, Yun Sui, Feng Xu, Ya-Qiu Jin
- Peer reviewed: yes. Confirmed in round four by D18 on IEEE Xplore (https://ieeexplore.ieee.org/document/10580967): "Global 4-D Ionospheric STEC Prediction Based on DeepONet for GNSS Rays", IEEE Transactions on Geoscience and Remote Sensing, vol. 62, article 5801420, published 2 July 2024, DOI 10.1109/TGRS.2024.3422150 (six author names shown on the page before "All Authors"). Access: full text (arXiv version); on Xplore only the abstract and the start of the introduction were read; no code.
- Summary: direct, non-recursive forecasting: the trunk takes ray coordinates and calendar time and is queried at future times (72 h ahead in a quiet period; storm test). Accuracy degrades in storms stronger than in training.
- Network: FC ReLU; branch 300 -> 30 hidden layers x 64 -> 300 (the text is inconsistent about depth); trunk sizes not found; dot product.
- Inputs -> outputs: branch = input function built from observed STEC at m Sobol-sampled scattered points via a kernel construction (not a regular lag window); trunk = satellite/receiver positions + year, day of year, sin/cos of second of day -> scalar STEC per ray and time.
- Task/data: forecasting; real GNSS STEC (US-CORS, IGS) plus NeQuick2 simulations. Storm RMSE (TECU) at one station 9.45 versus 18.91 (ANN) and 19.74 (random forest).
- Surfaced by: D3 (arXiv API), D5 (ionosphere / space-weather query); D18 (venue check).

**F2. Ionospheric follow-ups to DeepONet-STEC (four papers; the ROTI and PPP-RTK papers were read in full text in round four, the other two remain abstract only)**
- "Global Ionospheric ROTI Prediction Based on DeepONet", Zitong Wang, Dijia Cai, Haiyang Fu; https://ieeexplore.ieee.org/document/10840433 (https://doi.org/10.1109/isape62431.2024.10840433). Peer reviewed: yes, 2024 14th International Symposium on Antennas, Propagation and EM Theory (ISAPE). Access: full text (IEEE Xplore HTML, sections II-IV), upgraded in round four by D16 from abstract only; code not found. Summary: the DeepONet-STEC model (F1) is reused: it forecasts slant TEC for GNSS rays one day ahead and the rate-of-TEC index (ROTI) is then computed from the predicted STEC series; no new sequence-handling mechanism. Network: "both parts of the network are fully connected networks"; inner product; sizes not stated. Inputs: branch = not a lag window but a function "constructed using kernel functions" (Matern kernel, representer theorem) from the observed STEC; trunk = station and satellite coordinates and the time to be predicted. Outputs: STEC for a queried ray and future time; ROTI derived afterwards; direct (non-recursive) 24-hour-ahead forecast. Task/data: forecasting; real data (200 IGS stations, 1 Feb to 1 Mar 2023; 28 days for training, predictions for 1 March; a geomagnetic storm occurred in the period). Results: at one test station STEC RMSE 3.92 TECU and ROTI RMSE 0.03 TECU/min; over multiple stations STEC RMSE "approximately 10 TECU" and ROTI "around 0.1 TECU/min". A single test day and no baseline model. Surfaced by D8, D9; D16 (URL opened https://doi.org/10.1109/isape62431.2024.10840433); seen again in D18's Xplore search.
- "4D Ionospheric Assimilation Based on Deep Operator Regression for GNSS Rays", Haiyang Fu, Dijia Cai, Zitong Wang; URSI AP-RASC 2025, https://doi.org/10.46620/ursiaprasc25/updc3954: DeepONet data-assimilation framework for 4-D forecasting. Surfaced by D9 (verifies a D5 lead).
- "PPP-RTK Performance Analysis Using DeepONet-STEC Ionospheric Model Under Communication Constrained Scenarios", Zhuojun Jiang, Yeying Dai, Hou Yangfei, Hongyi Qian, Haiyang Fu; https://ieeexplore.ieee.org/document/11553663 (https://doi.org/10.1109/cait70489.2026.11553663). Peer reviewed: yes, 2026 China Aerospace Information Technology conference (CAIT), IEEE. Access: full text, partial (section II and most of section III; the positioning results at the end were truncated), upgraded in round four by D16 from abstract only; code not found. Summary: DeepONet-STEC forecasts are used as ionospheric corrections for precise positioning when the correction data link is down: the server trains the model on recent STEC and sends the weights to the user, who predicts corrections locally. Network: "The Branch Net receives historical ray coordinates and STEC values"; "The Trunk Net receives the spatial and temporal target coordinates"; dot-product fusion; sizes not stated. The training description as printed says the branch receives day d and "the Branch network" the next day; the second "Branch" is presumably a typo for the trunk / target side and is not resolvable from the text. Inputs: branch = previous day's rays (satellite and receiver coordinates, time, STEC); trunk = target ray coordinates and future time. Outputs: STEC for target rays 24-48 hours ahead (direct, non-recursive). Task/data: forecasting; real data (multi-constellation GNSS observations from augmentation networks in Xinjiang, Hubei and Guangdong, 15-24 June 2025; train 15-20 June, validation 21 June, test 22-24 June). Result: single-differenced STEC forecast error at 24-48 h "better than ... 2, 3 and 5 TECU" for high, middle and low latitude, against 3.32, 4.20 and 5.70 TECU for the CODE one-day predicted global ionosphere map; the baseline is an operational product, not another neural network. Surfaced by D9; D16 (URL opened https://doi.org/10.1109/cait70489.2026.11553663).
- "AION: Physics-informed machine learning advances forecasting of high-dimensional ionospheric spatiotemporal states", Jiayu Ma, Haiyang Fu, Yuhong Liu, Chaoshi Shang, Yeying Dai, Y. Q. Jin; The Innovation Informatics 2026, https://doi.org/10.59717/j.xinn-inform.2026.100037: built on DeepONet, maps external drivers to ionospheric states with differentiable governing equations; 24-h electron-temperature errors 54.5% better than IRI. Surfaced by D8, D9.

**F3. Bridging Hydrological Ensemble Simulation and Learning Using Deep Neural Operators (DeepONet-P and DeepONet-F)**
- Link: https://www.osti.gov/pages/biblio/2475279 (DOI 10.1029/2024WR037555)
- Authors: Alexander Y. Sun, Peishi Jiang, Pin Shuai, Xingyuan Chen
- Peer reviewed: yes, Water Resources Research 60(10), 2024. Access: full text (pages 4-9 of 17). No repo link; DeepONet-F built on the DeepONet-Grid-UQ code.
- Summary: a DeepONet surrogate of a hydrology model, then a separate sequence-to-sequence DeepONet-F trained on observed streamflow for forecasting and bias correction. The authors state that a DeepONet with t in a fixed [0, T] "cannot be applied directly to forecasting" and therefore train on moving-window pairs of lookback and forecast periods.
- Network: DeepONet-F: branch and trunk MLPs, 3 x 256, 100 outputs each, dot product; MC dropout (p = 0.25) for uncertainty. DeepONet-P: branch MLP 4 x 256 on 13 model parameters; Fourier-feature trunk on (x, y, t).
- Inputs -> outputs: DeepONet-F branch = meteorological forcing, static gage coordinates and simulated streamflow over the lookback period; trunk = time within the forecast period (lead time) -> streamflow, or the mismatch to the simulation. Lookback and forecast lengths not found.
- Task/data: forecasting; real observed USGS streamflow with Daymet forcing (surrogate stage simulated). No LSTM/transformer baseline found in the pages read.
- Surfaced by: D5 (query "DeepONet streamflow flood rainfall-runoff forecasting").

**F4. Spatio-Temporal DeepONets with Graph Neural Networks for Probabilistic Dengue Forecasting in Honduras (DeepONet-GNN)**
- Link: https://ieeexplore.ieee.org/document/11729621 ; https://doi.org/10.1109/ijcnn69854.2026.11729621
- Authors: Alejandro Jose Vargas Erazo, Jason David Torres Banegas, Luis Loo
- Peer reviewed: yes (conference), 2026 International Joint Conference on Neural Networks (IJCNN), 22-26 June 2026, Maastricht; added to Xplore 19 Oct 2026.
- Access: full text (IEEE Xplore HTML), upgraded in round four by D16 from abstract only. Tables II-V are images; the numbers below are those repeated in the text. Code: not found; "The epidemiological surveillance data are not publicly available due to institutional agreements".
- Summary: weekly dengue counts for 20 Honduran sanitary regions are forecast 1-4 weeks ahead from an 8-week climate and incidence history. The branch encodes the history; the trunk encodes the query (region embedding refined by a graph attention network, horizon, season, population). Output is a Negative Binomial distribution, recalibrated post hoc ([IEEE Xplore](https://ieeexplore.ieee.org/document/11729621)).
- Network: branch = "a 1D convolution over the 8-week window, followed by normalization, GELU nonlinearity, and projection to a 128-dimensional history embedding" (a 1D CNN, not an RNN). Trunk = learned 16-dimensional region embedding, refined by "a three-layer Graph Attention Network (GAT, 4 heads per layer) with skip connections over the spatial graph (k=6 neighbors, edge weights combining geographic distance and temporal correlation)", concatenated with horizon, sine/cosine week-of-year and log-population encodings, then an MLP to a 128-dimensional query embedding. The combination is not a dot product: "Branch and trunk embeddings are fused via multi-head cross-attention (4 heads) with residual connections, layer normalization, and dropout (p=0.25)". Heads: Negative Binomial mean and dispersion. About 500k parameters.
- Inputs: branch = "an 8-week history (56 features)": current and lagged temperature, precipitation, humidity, rainy days, rolling means, standardized anomalies, Aedes-suitability indices, current and lagged incidence with rolling statistics, and relative regional context; weekly sampling; climate from ERA5 (0.25 degree, weekly regional means). Trunk = region (via embedding and GAT), forecast horizon 1-4 weeks, seasonal phase, log-population.
- Outputs: probabilistic weekly case count for a queried region and horizon h in {1,2,3,4}; direct multi-horizon by querying the trunk, not autoregressive.
- Task/data: forecasting; real data (Honduras Ministry of Health weekly suspected dengue cases, May 2022 to April 2024, 20 regions; 720 complete region-weeks retained; about 5,200 supervised samples). Temporal split: train through March 2023, test April-November 2023. Baselines given the same 56 features: naive persistence, ridge, random forest, XGBoost, gradient-boosted quantile, LSTM (2 layers, 64 units).
- Results: DeepONet-GNN MAE **113.0** cases/week and CRPS 101.5 versus XGBoost MAE **147.9** (23.6% lower), random forest MAE 185.7 (correlation 0.96 versus 0.94 for DeepONet-GNN) and LSTM MAE **312.1** (correlation 0.55); 80% interval coverage 82.9% versus 70.7% for the gradient-boosted quantile model. By horizon: MAE 93.8 at 1 week to 103.9 at 4 weeks. Leave-one-region-out: correlation 0.66 for the base DeepONet without spatial encoding (MAE 654) rising to 0.76 (MAE 583) for the final model. Early warning at the P75 threshold: sensitivity 97.9%, specificity 97.4%.
- Caveats: stated by the authors: single training seed; 24 months of data; baselines exclude spatio-temporal transformers; the capital region has 2% coverage under leave-one-region-out. Noted by the D16 reader: the horizon table (MAE 93.8-103.9) is lower at every horizon than the headline MAE (113.0), which the text does not explain; there is no ablation of the cross-attention fusion against a dot product.
- Surfaced by: D8, D9; D16 (browser pass, URL opened https://doi.org/10.1109/ijcnn69854.2026.11729621); seen again in D19.

**F5. A deep operator network method for high-precision and robust real-time ocean wave prediction (DON-WP)**
- Link: https://doi.org/10.1063/5.0260108
- Authors: Haicheng Zhang, Qi Zhang, Pengcheng Li, Jiaxin Zhou, Daolin Xu
- Peer reviewed: yes, Physics of Fluids, March 2025. Access: abstract only.
- Summary / network: vanilla branch-trunk: the branch encodes historical wave heights, the trunk the prediction targets as evaluation points of the future signal; combined "through element-wise operations". No recurrent or attention module.
- Inputs -> outputs: historical wave heights (window not found); future time -> wave heights at multiple horizons, direct per trunk query.
- Task/data: forecasting; real wave-tank data. Trained on one sea state, more than 30% more accurate than an LSTM probabilistic model over most horizons.
- Surfaced by: D8, D9.

**F6. A comprehensive comparison study between Deep Operator networks neural network and long short-term memory for very short-term prediction of ship motion** (preprint title: "A comprehensive comparison study between DeepOnet and LSTM for very short-term prediction of ship motion")
- Link: https://doi.org/10.1007/s42241-025-0106-2 ; open version read in round three: https://www.researchsquare.com/article/rs-4943577/latest.pdf (DOI 10.21203/rs.3.rs-4943577/v1); earlier preprint https://doi.org/10.20944/preprints202403.0493.v1 ("Very Short-Term Prediction of Ship Motion Using Deep Operator Networks")
- Authors: Yong Sheng Zhao, Jin-xiu Zhao, Zi-zhong Wang, Si-nan Lu, Li Zou (journal record); the Research Square title page lists Yong Zhao, Jin-xiu Zhao, Zi-zhong Wang, Li Zou.
- Peer reviewed: yes, Journal of Hydrodynamics (OpenAlex year 2024; DOI suffix indicates a 2025 volume). The version read is the Research Square preprint of 30 Sep 2024 (CC BY 4.0, not peer reviewed).
- Access: full text (preprint), upgraded in round three by D14 from abstract only. Code: not found.
- Summary: a plain two-MLP DeepONet is tuned (layers, neurons, training fraction, loss, optimiser) and compared with an LSTM on roll, pitch and heave of a towed ship model in regular head waves. It is used "cause to effect": wave height is the input function and ship motion the output, unlike most ship-motion forecasters, which use the motion's own past.
- Network: branch and trunk both fully connected, 7 layers x 100 neurons after tuning (5 x 80 during tuning), tanh, dot product ("Einstein summation on y_branch and y_trunk"); Adam, lr 0.001, 10,000 iterations, MSE loss. No sequence model inside the DeepONet.
- Inputs: sliding-window samples; the branch receives 80 wave-height points (sampling 0.0125 s, so 1 s of wave history); the trunk "is fed a series of 20 degrees of freedom data points", i.e. motion data rather than a time coordinate. The three degrees of freedom are processed concurrently.
- Outputs: roll, pitch and heave at prediction steps 1, 5, 10, 15 and 20 (20 steps = 0.25 s).
- Task/data: forecasting; real model-test data (Iowa Institute of Hydraulic Research wave basin, DTMB 5512 model, regular head waves, Fr 0.28, four wave heights; 1,600 points per condition; 70/30 split). Baseline LSTM (5 x 100, input length 80). MSE, DeepONet versus LSTM: roll 2.258e-5 vs 5.395e-4 (5 steps) and 2.022e-5 vs 8.490e-4 (20 steps); heave 1.845e-2 vs 1.133e-1 (5) and 1.889e-2 vs 2.290e-1 (20); pitch 1.893e-4 vs 1.782e-4 (5) and 1.579e-3 vs 4.452e-4 (20), so the LSTM is better on pitch at 5 and 20 steps.
- Corrected in round three: the earlier report had "plain DeepONet, wave -> motion" from the abstract and repeated the abstract's "about ten times more accurate than LSTM". The full text shows a 1 s lookback, motion points in the trunk, a horizon of at most 0.25 s, regular-wave tank tests only, and an LSTM win on pitch.
- Surfaced by: D8 (Lu et al. citing list; resolves leads in D1, D5, D7); D14 (full-text upgrade; Unpaywall green location at Research Square).

**F7. Modeling of a hinged-raft wave energy converter via deep operator learning and wave tank experiments**
- Link: https://doi.org/10.1016/j.apenergy.2023.121072 ; open version read: https://tethys-engineering.pnnl.gov/sites/default/files/publications/Zhang_etal_2023.pdf
- Authors: Jincheng Zhang, Xiaowei Zhao, Deborah M. Greaves, Siya Jin
- Peer reviewed: yes, Applied Energy 341 (2023) 121072.
- Access: full text (publisher PDF hosted by PNNL Tethys Engineering), upgraded in round three by D14 from abstract only. Code: not found.
- Summary: converter identification posed as operator approximation (wave-elevation function -> motion function), giving a continuous-time model that avoids the error accumulation of discrete-time multi-step prediction. A second branch keeps the initial converter state and the wave input on separate paths.
- Network: Branch Net 1 (wave elevation) 100-200-200; Branch Net 2 takes [output of Branch 1, initial condition], 203-200-200; Trunk Net 1-200-200-600 on time; dot product plus bias. All fully connected; no recurrent layers.
- Inputs: wave elevation at 100 sensor points on a uniform 0.5 s grid over a 50 s domain (full scale); initial condition [vertical displacement, front-raft pitch, back-raft pitch]; continuous time t in the trunk.
- Outputs: vertical displacement, front-raft pitch and back-raft pitch at any time in the 50 s domain (one shot, not recursive).
- Task/data: system identification ("digital wave tank"); real experiments in the University of Plymouth Ocean Basin on a 1:50 hinged-raft converter; each run about 1.1 h at full scale; time-ordered split (validation = 60-80% of time instants, test = last 20%); four further runs with new random wave phases. Baselines: linear model, MLP, CNN, LSTM, GRU; the paper states the DeepONet "achieves higher accuracy than all of them" (only one table cell was extracted cleanly: linear model RMSE 0.401 for z in case 1; the DeepONet cells were not captured).
- Surfaced by: D9 (Q-OA1); D14 (full-text upgrade; WebSearch -> PNNL Tethys PDF).

**F8. A multi-fidelity deep operator network (DeepONet) for fusing simulation and monitoring data: Application to real-time settlement prediction during tunnel construction**
- Link: https://arxiv.org/abs/2310.00057 ; DOI 10.1016/j.engappai.2024.108156
- Authors: Chen Xu, Ba Trung Cao, Yong Yuan, Guenther Meschke
- Peer reviewed: yes, Engineering Applications of Artificial Intelligence, 2024; arXiv v2 read.
- Access: full text, upgraded in round three by D14 from abstract only. Code: none (JAX on Google Colab is named).
- Summary: a low-fidelity DeepONet trained on finite-element simulations is frozen and a small residual DeepONet is trained online on sparse "monitoring" values; causality is imposed by pre-processing the input history as in Causality-DeepONet (C1).
- Network: modified DeepONet of Wang et al. 2022 (two extra encoders mixed into every hidden layer), inner product output. Low-fidelity subnet 3 layers x 100, residual subnet 2 layers x 100, tanh; G_H = G_L + G_R; the low-fidelity prediction is appended to the residual net's trunk input. No GRU, LSTM or attention.
- Inputs: branch = full history of tail-void grouting pressure and face support pressure from step 1 to the current step, in reversed order and zero-padded to 64 slots each (128 values); trunk = surface coordinates.
- Outputs: settlement field at 126 surface nodes at the current excavation step; repeated per step, not a multi-step forecast.
- Task/data: field reconstruction during excavation; simulated. Low-fidelity: 100 FE simulations x 64 steps x 126 points. The high-fidelity "monitoring" data are synthetic: held-out simulations scaled by a factor and perturbed with Gaussian noise, at 15 virtual sensors. Low-fidelity test R2 0.9867; R2 0.9627 / 0.9268 / 0.8649 at about 15 / 35 / 55% discrepancy; online training under 1 min per step with transfer learning. No comparison with other architectures.
- Corrected in round three: the earlier report classed this entry as real monitoring data fused with simulation (Real + Sim), from the abstract. The full text shows the monitoring data are synthetic, so the entry is Sim.
- Surfaced by: D3, D4, D8; D14 (full-text upgrade).

**F9. STeP-Diff: Spatio-Temporal Physics-Informed Diffusion Models for Mobile Fine-Grained Pollution Forecasting**
- Link: https://arxiv.org/abs/2512.04385
- Authors: Nan Zhou et al.; corresponding authors named in the PDF footnote are Xinlei Chen and Huandong Wang.
- Peer reviewed: no venue stated (preprint, Dec 2025).
- Access: full text (first 100,000 characters of the arXiv HTML) + code (https://github.com/Munan222/STeP-Diff-for-Air-Pollution-Forecasting), upgraded in round three by D14 from abstract only.
- Summary: a DeepONet produces a spatial estimate from incomplete mobile-sensor measurements; the estimate conditions a CSDI-style diffusion model regularised by a convection-diffusion PDE. The DeepONet is a spatial feature extractor, not the temporal model.
- Network: DeepONet branch encodes the observations, trunk encodes the observation mask (not coordinates), dot product; only "FNN architecture" is stated, no sizes. Its output is one conditional input of the denoiser, which has temporal and feature Transformer layers per residual block (default 4 layers; the same section says 6 performed best).
- Inputs: PM2.5 on 500 m x 500 m cells and 1-hour slices; observed history L1 and forecast length L2 are split from a window L = L1 + L2; numeric L1 and L2 not found in the portion read.
- Outputs: spatio-temporal PM2.5 field over the target period (10 x 10 cells for a 5 km x 5 km sub-region).
- Task/data: forecasting from incomplete data; real (59 self-built portable sensors: 27 cars in Nanjing, 17-30 April 2023, and 32 buses in Changshu, 7-22 June 2021; 336 hourly slices per sub-region; national stations as extra ground truth). 16 baselines including DeepONet, CSDI, AirFormer and AirPhyNet. MAE / RMSE / MAPE: Changshu mobile 1.30 / 3.52 / 0.17; Nanjing mobile 0.95 / 2.94 / 0.15. The reader flagged that the headline improvement percentages do not match the results table.
- Surfaced by: D3 (arXiv API); D14 (full-text upgrade).

**F10. GenONet: A Generative Operator Network for High-Resolution Precipitation Nowcasting**
- Link: https://arxiv.org/abs/2609.00544
- Authors: Mohammad Kian Golkar, Luciano Alves de Oliveira, Mohammad Khanjani
- Peer reviewed: no (preprint, Sep 2026).
- Access: full text (PDF converted to text), upgraded in round three by D14 from abstract only. Code: not found.
- Summary: a "Spatio-Temporal U-DeepONet" generator maps a sequence of past radar images to the precipitation field at queried future times and is trained adversarially with a 3D discriminator; an optional physics regulariser uses auxiliary data at 30-minute resolution.
- Network: branch = 3D-CNN-enhanced U-Net encoding the radar sequence into one latent feature map; trunk = MLP over future time coordinates with sinusoidal positional encoding, SiLU, embedding dimension 128, 8 linear layers; inner product of branch and trunk outputs, then projection to a single-channel field; discriminator = spatio-temporal 3D network on clips of 3 consecutive frames.
- Inputs: 15 input frames (previous 75 min at 5-minute intervals) into the branch; future time coordinate into the trunk. In the physics-regularised experiments: 3 input frames at 30-minute intervals.
- Outputs: precipitation field at each requested lead time, 36 frames up to 180 min (6 frames in the 30-minute configuration); direct, not autoregressive.
- Task/data: nowcasting; real KNMI national radar composites for the Netherlands, 2008-2018, 256 km x 256 km crops at 1 km/pixel; chronological split 2008-2014 / 2015-2016 / 2017-2018. Baselines UNet, SmaAtUNet, GAN-UNet, RainNet, DGMR. One table fragment (columns not identified in the extraction) reads CSI(0.1 mm/h) 0.4941 vs 0.4690 and MAE 0.2617 vs 0.2678; the text says GenONet is comparable at +30 min and best at longer leads and higher intensities.
- Surfaced by: D3, D7; D14 (full-text upgrade).

**F11. Comparative Studies of Neural Operators For Traffic State Estimation**
- Link: https://par.nsf.gov/servlets/purl/10639431 (DOI 10.1109/ITSC58415.2024.10920089)
- Authors: Qi Gao, Xuan Di
- Peer reviewed: yes, IEEE ITSC 2024. Access: full text (pages 1-4) + code (https://github.com/CU-DitecT/TSE_NOs_Compare; underscores inferred, not opened).
- Summary / network: standard DeepONet (branch on initial/boundary conditions, trunk on space-time grid coordinates) and POD-DeepONet benchmarked against FNO, TFNO and MWT. Estimation rather than forecasting from history.
- Task/data: real NGSIM US-101 + simulated LWR/ARZ. With boundary conditions, L2 error: TFNO 0.1576, POD-DeepONet 0.1734, DeepONet 0.1772, FNO 0.2158.
- Surfaced by: D5.

**F12. Physics-Informed Operator Learning for Hemodynamic Modeling**
- Link: https://arxiv.org/abs/2509.17293
- Authors: Ryan Chappell, Chayan Banerjee, Kien Nguyen, Clinton Fookes
- Peer reviewed: "to appear" in DICTA 2025; the version read is arXiv v1.
- Access: full text, upgraded in round three by D14 from abstract only. Code: not found.
- Summary: a frozen, pre-trained PI-DeepONet (Taylor-based physics loss) supervises a student temporal network ("PITN-Base") for cuffless blood pressure from bioimpedance. The DeepONet is a distillation teacher, not the deployed sequence model, and on its own it is clearly worse than the temporal network.
- Network: teacher = DeepONet with standard branch (input-function values at sensor locations) and trunk (query locations), sum of products plus bias; sizes not reported. Student temporal block = FFT dominant-frequency estimation, reshape to 2D, multi-scale 2D Inception convolutions, residual connections (not recurrent).
- Inputs: wearable bioimpedance signals, amplitude-normalised; window length and sampling rate not found; trunk query not clearly defined.
- Outputs: beat-to-beat blood pressure.
- Task/data: estimation; demo dataset of the PITN-Full paper (wearable recordings, 9 subjects; apparently real). Correlation / RMSE: PITN-Full 0.766 / 4.452; PITN-Base 0.725 / 4.696; DeepONet 0.579 / 6.603; PI-DeepONet 0.678 / 5.510; distilled students 0.768 / 4.575 and 0.770 / 4.501. The body text gives different DeepONet / PI-DeepONet numbers (0.40 / 8.02 and 0.62 / 6.24).
- Surfaced by: D5 (hemodynamics query); D14 (full-text upgrade).

**F13. Physics-Informed DeepONet With Ensemble Pretraining and Dynamic Loss Weighting for Lithium-Ion Battery State-of-Health Estimation**
- Link: https://ieeexplore.ieee.org/document/11657341 ; https://doi.org/10.1109/jsen.2026.3722518
- Authors: Jiahao Luo, Jingyang Tian, Yongxin Huang, Liyan Zhu, Zhekang Dong
- Peer reviewed: yes, IEEE Sensors Journal, vol. 26, issue 19, 1 Oct 2026, pp. 29106-29120.
- Access: full text, partial (IEEE Xplore HTML; sections II, III and the conclusion read; the results section was read only at its start and its tables are images), upgraded in round four by D16 from abstract only. Code: not found.
- Summary: **not a history-window forecaster**: it is per-cycle estimation. SOH of a cell at a given cycle is estimated from 16 hand-crafted features of that cycle's charging curve (branch) and the cycle index (trunk). A second network learns the right-hand side of a degradation ODE and its residual is penalised; a soft monotonicity loss and a distillation loss to a pretrained copy are added with scheduled weights ([IEEE Xplore](https://ieeexplore.ieee.org/document/11657341)).
- Network: branch = MLP with sine activations on x in R^16; trunk = MLP with sine activations on the scalar cycle index t; inner product, then a small output network H: u_hat(x,t) = H(sum_k Phi_k(x) Psi_k(t)). The authors state: "Unlike the standard DeepONet that maps infinite-dimensional function spaces to solution operators, our architecture repurposes the branch-trunk structure for this condition-time decoupling". A dynamics network takes [x, t, u_hat, du/dx, du/dt]. No recurrent or attention component.
- Inputs: 16 features from the constant-current and constant-voltage charging phases of one cycle (voltage and current statistics, charge capacities and charge times), z-scored; cycle index to the trunk. Training uses pairs of consecutive cycles for the monotonicity term.
- Outputs: SOH (percent of nominal capacity) for the queried cycle.
- Task/data: estimation; real data (XJTU, TJU and MIT battery ageing datasets, "310 cells and over 166 000 cycle-level samples"; test set of unseen cells). Baselines: MLP, CNN, LSTM, Attention-BiLSTM, Transformer, a PINN, and DeepONet without physics. Abstract: "up to 29.8% root-mean-squared error (RMSE) reduction compared to the best data-driven baseline and 40.6% compared to the standard PINN". Table values not read.
- Surfaced by: D8, D9; D16 (browser pass, URL opened https://doi.org/10.1109/jsen.2026.3722518).

**F14. An Interpretable Physics-Constrained Deep Operator Network for Battery Internal Temperature Estimation With Limited Data (PC-DeepONet)**
- Link: https://ieeexplore.ieee.org/document/11121669 ; https://doi.org/10.1109/tte.2025.3597452
- Authors: Dong Lu, Fei Ren, Changlong Li, Kailong Liu, Naxin Cui
- Peer reviewed: yes, IEEE Transactions on Transportation Electrification, vol. 11, issue 6, December 2025, pp. 13191-13202.
- Access: full text (IEEE Xplore HTML), upgraded in round four from abstract only: D16 read sections I-II and the conclusion, D18 read sections III-V. Table IV read from screenshots of the table image (could contain misread digits); Table V only partly legible; baseline numbers exist only in figures. Code: not found.
- Summary: both the branch and the trunk of a DeepONet are replaced by stacked GRUs. The branch reads a short sliding window of measured voltage, current, surface temperature and SOC; the trunk reads the matching window of time indices, which is unusual. The dot product passes through a trainable "parameter layer" and is trained with a data loss plus the residuals of a two-state lumped thermal model whose parameters are learned by backpropagation. A history-input model, but it is state estimation at the current time, not forecasting ([IEEE Xplore](https://ieeexplore.ieee.org/document/11121669)).
- Network: branch = 3 GRU layers, 30 hidden units each, then a fully connected layer on the final hidden state; trunk = "also utilizes a GRU-based network" with identical hyperparameters, input is the time-index vector; dot product; then the core-temperature estimate is a parameter layer times the operator output. Dropout 0.2, batch size 256, Adam with lr 0.001. Loss weights by "log dynamic weight averaging".
- Inputs: branch = matrix of [V, I, T_s, SOC] over 7 consecutive samples (l = 6, chosen "based on preliminary experiments"), min-max scaled; trunk = the 7 matching time stamps. Sampling interval: not found.
- Outputs: internal (core) temperature at the current time step.
- Task/data: state estimation; real laboratory data (custom 25 Ah NCA/graphite battery with thermocouples for internal and surface temperature; chamber at 0, 25 and 40 degrees C; UDDS, DST, 0.5 C and 1 C constant-current profiles). Training uses only the 25 degrees C UDDS run; every other profile and temperature is test data.
- Results (Table IV, MAE / RMSE / max error in degrees C, read from an image): 25 C: DST 0.17 / 0.21 / 0.74; 1 C 0.16 / 0.20 / 0.57. 0 C: UDDS 0.07 / 0.12 / 0.43; 1 C 0.20 / 0.36 / 1.03. 40 C: DST 0.07 / 0.12 / 0.37; 1 C 0.21 / 0.25 / 0.90. Baselines: a "traditional GRU network" of the same size, the same GRU-based DeepONet without physics constraints, and the embedded physical model alone; their numbers appear only in figures. Text: relative to the DeepONet without physics, RMSE is lower by 59.5% at 0 C and 35.9% at 40 C on the 1 C profile; the plain GRU's maximum error exceeds 3 C under constant current; the physical model alone is better than the GRU and comparable to the unconstrained DeepONet on dynamic profiles. With 40% of the training run all methods have validation MAE "around 0.3" C. No LSTM, Transformer or FNO baseline. Inconsistency noted by the reader: the conclusion's "0.26 C at 0 C and 0.13 C at 40 C" are the 0.5 C-profile values, whereas the percentage reductions are quoted for the 1 C profile. Stated limitation: learned thermal parameters may be non-unique.
- Surfaced by: D9; D16 (browser pass, URL opened https://doi.org/10.1109/tte.2025.3597452); D18 (sections III-V and table re-read, URL opened https://ieeexplore.ieee.org/document/11121669).

**F15. A Deep-Pollutant-Spatial-Operator-Network (DPSON) for spatial estimation of PM2.5, PM10, O3 and NO2, case study at Delhi, India**
- Link: https://doi.org/10.5194/egusphere-egu25-20076
- Authors: Subhojit Mandal, Mainak Thakur, Vigneshkumar Balamurugan, Jia Chen, Arijit Roy
- Peer reviewed: no (EGU 2025 conference abstract). Access: full abstract.
- Summary / network: the branch embeds pollutant observations at 40 ground stations plus static covariates and a distance-assisted location embedding; the trunk takes the embedding and covariates of an unsampled location. Spatial per timestamp; it does not forecast in time.
- Task/data: real air-quality data; test R2 0.85-0.88.
- Surfaced by: D9.

**F16. Prediction of flight delay using deep operator network with gradient-mayfly optimisation algorithm**
- Link: https://doi.org/10.1016/j.eswa.2024.123306 ; open version read: https://dspace.lib.cranfield.ac.uk/bitstreams/80f83d59-5900-4e7e-bd59-fde365c1e299/download
- Authors: Desmond Bala Bisandu, Irene Moulitsas
- Peer reviewed: yes, Expert Systems with Applications 247 (2024) 123306.
- Access: full text read by excerpts (partial), upgraded in round three by D14 from abstract only. Code: not found.
- Summary: features are fused by a deep residual network, then a DeepONet whose weights are updated by a "gradient-mayfly" algorithm predicts delay. A tabular regression use of DeepONet with no sequence input; not relevant to history-input design.
- Network: standard branch + trunk combined at the output; tuned settings: 3 hidden layers, batch size 150, learning rate 0.001, ReLU. No sequence model.
- Inputs: fused tabular features after Box-Cox transformation; what the trunk receives was not captured. Outputs: flight delay value.
- Task/data: regression on real flight records (the earlier abstract read names US Bureau of Transportation Statistics on-time data; the dataset name was not captured in the full-text excerpts); compared with Deep LSTM variants and plain DeepONet (values not extracted reliably).
- Surfaced by: D8, D9; D14 (partial full-text upgrade via Unpaywall -> Cranfield CERES).

**F17. A DeepONet surrogate for accelerating distributed hydrological model simulations**
- Link: https://doi.org/10.1016/j.jhydrol.2026.135311 ; EGU26 abstract https://doi.org/10.5194/egusphere-egu26-10995
- Authors: Tao Wang, Jiaxin Shi, Zhongjing Wang, Jingjing Duan
- Peer reviewed: journal article yes (Journal of Hydrology 2026); EGU abstract no. Access: abstract only (EGU abstract).
- Summary / network: branch takes distributed-model parameters; trunk takes spatio-temporal coordinates of runoff outputs. A calibration surrogate, not sequence-input forecasting. Median KGE above 0.85.
- Surfaced by: D9 (verifies a D5 lead).

**F18. Few-Shot Active Power Margin Assessment for Wind Farms based on a Physics-Data-Driven Approach (MODNO + PI-LoRA)**
- Link: https://ieeexplore.ieee.org/document/11695472 ; https://doi.org/10.1109/cyber71431.2026.11695472
- Authors: Shenkai Pan, Hairong Luo, Xutao Li, Yong Ren, Bingtuan Gao
- Peer reviewed: yes (conference), 2026 IEEE 16th International Conference on CYBER Technology in Automation, Control, and Intelligent Systems (CYBER), 21-25 July 2026, Florence; added to Xplore 23 Sept 2026.
- Access: full text (IEEE Xplore HTML, sections II-V), upgraded in round four by D16 from abstract only. Table I was read by D18 from a screenshot of the table image (could contain a misread digit). Code: not found.
- Summary: the active power margin (available minus current output) of a wind farm is estimated from a 24-step history window plus the current operating state. A mixture of K DeepONet-style "experts" (history in the branch, current state in the trunk) is combined by a gating network, pretrained on source segments and adapted to a target segment with LoRA using 3% of labels. A hinge loss keeps the output between zero and a power-curve upper bound ([IEEE Xplore](https://ieeexplore.ieee.org/document/11695472)).
- Network: for expert k: z_b = B_k(X_(t-L:t-1)) ("temporal branch"), z_t = T_k(x_t) ("state trunk"); combination by Hadamard product followed by a nonlinearity and a linear layer with softplus, not a plain inner product. Gating: softmax over g_k(x_t); output = weighted sum over experts. The type of the branch encoder (MLP or recurrent), K, and layer sizes are not stated. LoRA matrices added to the linear layers; backbone frozen during adaptation.
- Inputs: five variables per step (wind speed, active output power, pitch angle, rotor speed, curtailment ratio). Branch = previous L = 24 steps at a 1-second sampling interval; trunk = the current state vector x_t (not a time coordinate).
- Outputs: active power margin at the current time t (a nowcast of an unmeasured quantity, single value), not a future horizon.
- Task/data: nowcasting; "a controlled multi-site benchmark dataset" of one 100 MW wind farm (three source segments of 1,400 steps, one target segment of 700 steps). The text refers to "the generated available power samples", which indicates synthetic data; the paper does not say the data are measured. Target labels: 3% train, 3% validation.
- Results (Table I, MAE MW / RMSE MW / R2, read from an image): MLP 13.7671 / 14.6726 / -5.9637; LSTM 13.8760 / 14.8899 / -6.1715; PI-DeepONet 14.2908 / 15.2517 / -6.5242; proposed 0.3328 / 0.4498 / 0.9935. **Unreliable comparison**: all three baselines have R2 near -6 and errors of about 14 MW on a 100 MW farm, far worse than predicting the mean and nearly identical to each other. The D18 reader's judgement is that the baselines were evaluated without any adaptation to the target segment (a constant offset), so the 40-fold gap says little about architecture.
- Surfaced by: D9; D16 (browser pass, URL opened https://doi.org/10.1109/cyber71431.2026.11695472); D18 (table re-read).

**F19. Deep Learning Models for Forecasting of Long Duration Redox Flow Battery Performance and Degradation**
- Link: https://doi.org/10.1149/ma2024-023389mtgabs
- Authors: Emily Saldanha, Amanda Howard, Yunxiang Chen, Yucheng Fu, Jie Bao, Wei Wang, Vincent Sprenkle
- Peer reviewed: no (ECS meeting abstract, 2024). Access: abstract only.
- Summary: compares Autoformer and PatchTST with DeepONets for forecasting voltage curves and degradation; the DeepONet predicts voltage from operating parameters and state of charge. No numbers in the abstract. Synthetic training data. The only record that names PatchTST/Autoformer next to DeepONet.
- Surfaced by: D9.

**F20. A Comparative Study on Deep Learning Models for COVID-19 Forecast**
- Link: https://doi.org/10.3390/healthcare11172400 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC10486679/
- Authors: Ziyuan Guo, Qingyi Lin, Xuhui Meng
- Peer reviewed: yes, Healthcare (MDPI), 2023.
- Access: full text (PubMed Central), upgraded in round three by D14 from a search snippet. Code: none; data "on request".
- Summary: LSTM, a PINN (damped-oscillator prior) and a plain DeepONet are compared on one global daily-case series for 2021. No model is uniformly best, and the paper's own tables are internally inconsistent.
- Network: DeepONet branch and trunk each 2 hidden layers x 50, output dimension 120, dot product; no sequence model. LSTM: one hidden layer of 100. PINN: 2 x 32.
- Inputs: branch = sampled values of the series over a sliding window (window sizes 60, 100, 120, 140 tested; 120 best for DeepONet); trunk = time t. Seven-day moving average and normalisation applied.
- Outputs: cases over a prediction window the same size as the training window; standard case trains on the first 240 days and forecasts the remaining 120; long-term case trains on 220 and forecasts 180.
- Task/data: forecasting; real worldwide daily new cases (Johns Hopkins CSSE, 1 Jan-31 Dec 2021; a single series). Relative L2, LSTM / DeepONet by window: 37.1 / 17.4% (60), 10.3 / 16.1% (100), 15.7 / 6.2% (120), 16.3 / 17.2% (140). Standard case: LSTM 6.2%, PINN 13.0%, DeepONet 10.3%; long-term case: LSTM 25.4%, PINN 17.6%, DeepONet 14.7%. The reader noted that one table appears to swap the LSTM and DeepONet values relative to the text.
- Surfaced by: D5 (snippet), D8 (record confirmed), D14 (full-text upgrade).

**F21. Comparisons of DeepONet with sequence models on simulated data (abstract only)**
- "LSTM and DeepONet Surrogate Models for Particle Trajectory and Bed Segregation Prediction in Magnetically Fluidized Beds", Zhiheng Fan et al.; Industrial & Engineering Chemistry Research, Nov 2026, https://doi.org/10.1021/acs.iecr.6c03881; code record https://doi.org/10.5281/zenodo.23683856 (D9). Both models R2 > 0.99; DeepONet has narrower ensemble error bounds, LSTM lower cost. Branch/trunk inputs not found. Surfaced by D8, D9.
- "High-fidelity modeling of pressurized water reactor flow fields for data-driven applications", Logan A. Burnett et al.; Energy 2026, https://doi.org/10.1016/j.energy.2026.142104 (arXiv 2605.24763). Negative result: for short-term autoregressive prediction, ConvLSTM "significantly outperform[s]" LSTM and DeepONet. Surfaced by D8.
- "Spatio-temporal Neural Surrogates for Agent-Based Burn Wound Models", Roland V. Bumbuc et al.; Research Square preprint 2026 (not peer reviewed), https://doi.org/10.21203/rs.3.rs-9937754/v1. DeepONet most accurate under temporal interpolation and extrapolation; physics-informed variants give no consistent gain. Surfaced by D8.
- "Neural Operators for Modeling of Neuronal Electrophysiological Dynamics under Complex Stimulation", Yichen Wang, Wenlian Lu; https://ieeexplore.ieee.org/document/11635332 (https://doi.org/10.1109/ccssta69471.2026.11635332). Peer reviewed: yes, 2026 IEEE 27th China Conference on System Simulation Technology and its Applications (CCSSTA), 10-12 July 2026, Hohhot. Access: full text + code (IEEE Xplore HTML, all sections, upgraded in round four by D18 from a one-line record; repository URL printed in the paper, https://github.com/Noah4272357/neuron_model_operator.git, not opened); Tables I-III read from screenshots of the table images. Summary: a benchmark of four operator learners (DeepONet, FNO, wavelet neural operator, Fourier Transformer) on the map from a 300 ms stimulation-current waveform to the membrane-voltage waveform of a Hodgkin-Huxley neuron. DeepONet is a baseline that loses; the paper proposes no DeepONet modification. **Not a history-input model** in this review's sense: the network is not causal and sees the whole waveform. Network (DeepONet): vanilla; branch on the sampled current, trunk on query time, dot product plus bias; 2.085M parameters, "width 256, depth 10" (FNO 6.362M; WNO 2.221M; Fourier Transformer 1.252M). Inputs: the whole current trajectory over 300 ms sampled every 0.1 ms (3,000 points) in the branch; time in the trunk. Outputs: the whole voltage trajectory on the same grid, one shot. Task/data: simulated (Hodgkin-Huxley equations; multi-square-wave and Poisson shot-noise currents; 5,000 current-voltage pairs per dataset, 4,500 / 500). Results (relative L2 / spike-time accuracy within 0.5 ms, read from table images): multi-square-wave: FNO 0.0119 / 0.9871; DeepONet 0.2318 / 0.2457; WNO 0.2012 / 0.4892; Fourier Transformer 0.2236 / 0.4022. Poisson: FNO 0.0172 / 0.9706; DeepONet 0.2493 / 0.0801; WNO 0.1231 / 0.7703; Fourier Transformer 0.2418 / 0.1393. A negative data point: a 2M-parameter MLP-branch DeepONet with a 3,000-sample input reaches about 23-25% relative L2 on spiking dynamics against 1-2% for FNO and essentially fails to place spikes under Poisson input. Stated limitation: test data come from the same current families as training. Surfaced by D9; D18 (browser pass, URL opened https://doi.org/10.1109/ccssta69471.2026.11635332).
- Round-three additions (D12): GitHub mirror for the fluidized-bed paper, https://github.com/zhihengfan28/DeepLearning-for-MFB (particle-wise LSTM, particle-wise DeepONet and a shared DeepONet tested on unseen particle IDs; next-step positions; CFD-DEM data, 9,240 particles). Repository for the burn-wound paper, https://github.com/youwillfindinfinity/Spatio-temporal-Neural-Surrogates-for-Agent-Based-Burn-Wound-Models, where DeepONet appears "ablation only" beside a point-wise network, a U-Net and an STA-LSTM.

**F22. Learning the Hodgkin-Huxley model with operator learning techniques**
- Link: https://doi.org/10.1016/j.cma.2024.117381 ; open version read: https://arxiv.org/html/2406.02173
- Authors: Centofanti, Ghiotto, Pavarino (surnames as in the notes)
- Peer reviewed: yes, CMAME 2024.
- Access: full text; an unresolved lead in the earlier report (D1, D8), read in round three by D14. Code promised, no URL.
- Summary: DeepONet, FNO and WNO are compared for mapping an applied current to the membrane-potential trajectory. RNN / GRU / LSTM branches are mentioned only as possibilities.
- Network: DeepONet with feed-forward branch [700] x 4 and trunk [700] x 3 (3.4M parameters), layer normalisation and adaptive activations.
- Inputs -> outputs: the branch receives a 3-value encoding of the square current pulse (start, end, intensity), not the sampled signal; the trunk receives 500 time points -> membrane potential over time.
- Task/data: surrogate; simulated (2,000 solutions, 1,600 / 400). Mean relative L2: DeepONet about 2.2%, FNO about 1.4%, WNO about 3.3%.
- Corrected in round three: the earlier report left open whether a recurrent branch is used. It is not.
- Surfaced by: D1, D8 (lead); D14 (full text).

**F23. Identifying Trustworthiness Challenges in Deep Learning Models for Continental-Scale Water Quality Prediction** (DeepONet versus LSTM versus Informer on 482 basins)
- Link: https://arxiv.org/abs/2503.09947 ; journal DOI https://doi.org/10.1016/j.ynexs.2025.100104
- Authors: Xiaobo Xia, Xiaofeng Liu, Jiale Liu, Kuai Fang, Lu Lu, Samet Oymak, William S. Currie, Tongliang Liu
- Peer reviewed: yes per the OpenAlex record (Nexus, 30 October 2025); the arXiv page names no venue.
- Access: full text + code (https://github.com/xiaoboxia/TrustEval-DeepWQ); the first 100,000 characters and the supplementary tables were read, the Methods layer table was not located.
- Summary: a trustworthiness benchmark (accuracy disparity, robustness, uncertainty, interpretability, spatial generalisation) of three multi-task models, LSTM, DeepONet and Informer, each predicting 20 water-quality variables for 482 US basins over 1982-2018. The three models are statistically tied in accuracy; DeepONet is the most robust to corrupted data.
- Network: branch = MLP-BatchNorm-LeakyReLU blocks encoding dynamic forcings plus static basin attributes; trunk = same block type encoding longitude and latitude; element-wise multiplication followed by a further "D network". No recurrent or attention encoder inside the DeepONet.
- Inputs: 25 time-series variables and 49 static GAGES-II attributes. The text describes the branch as encoding "dynamic forcings over a temporal window", but the Results state that DeepONet "uses same-day forcings to predict same-day outputs"; the DeepONet window length is not stated (a conflict inside the paper as read), so the comparison may be a same-day MLP DeepONet against a 365-day LSTM (2 layers x 512) and a 365-day Informer.
- Outputs: 20 daily water-quality variables per basin.
- Task/data: prediction (not multi-step forecasting); real measured data (USGS NWIS, gridMET, GLASS, NADP/NTN, GAGES-II).
- Results: median KGE LSTM / DeepONet / Informer 0.94 / 0.93 / 0.94 (temperature) and 0.80 / 0.79 / 0.79 (dissolved oxygen); under spatial hold-out 0.89 / 0.88 / 0.91 and 0.72 / 0.72 / 0.74, with no statistically significant difference. Robustness slopes: outliers -1.2 per 10% corruption for DeepONet versus -3.8 for Informer; random noise -0.2 (features) and -0.4 (targets) versus -0.6 and -1.1 for LSTM; adversarial feature perturbation -0.3 versus -1.0 for LSTM.
- Surfaced by: D11 (OpenAlex query: DeepONet terms AND transformer / self-attention / Kolmogorov-Arnold AND time series / forecasting terms; arXiv title search); D12 (OpenReview API term "deeponet"; GitHub README search).
- Also recorded by D12 (abstract + repository README; OpenReview mirror https://openreview.net/forum?id=zXDivi58m7; the arXiv comments field says accepted by Nexus, Cell Press): "The architecture with the strongest baseline performance (LSTM) proves most vulnerable under data corruption".
- Full text also read by D15 (first 100k of 158k characters), which adds: branch and trunk are each seven MLP-BatchNorm-LeakyReLU blocks of width 1024, and the "D network" has two blocks of 512 and 256 plus a final MLP. D15 confirms the text describes DeepONet as using same-day forcings while LSTM and Informer use a 365-day window, so the ranking partly reflects input design. D15 summarises the ranking as LSTM best overall, DeepONet second, Informer third (median KGE for weathering variables: LSTM 0.62-0.76, DeepONet 0.57-0.73, Informer 0.43-0.64), whereas D11 reports no statistically significant difference on the variables it quotes; the two readings quote different variable groups. D15 also notes that DeepONet overfits the continental distribution: at the Maumee River site it scored highest on the standard test set (KGE 0.64 versus 0.57 Informer, 0.55 LSTM) but overestimated total phosphorus on independent high-frequency data (PBIAS -12.7%). Test years 1985, 1990, ..., 2015.

**F24. A Physics-Informed Deep Learning Approach for HDGT Compressor Performance Simulation**
- Link: https://doi.org/10.1115/gt2024-124689
- Authors: Manman Wei, Xiaomo Jiang, Yiyang Liu, Xin Ge
- Peer reviewed: yes (conference), ASME Turbo Expo GT2024. Access: abstract only (OpenAlex). Code: not found.
- Summary: a DeepONet "constructed with reference to the structure of the physics-based model" replaces a heat-balance model of a heavy-duty gas-turbine compressor and predicts mass flow and efficiency; evaluated against measured data, with a comparison to an LSTM reported as favourable. Network, input window, trunk input: not found.
- Task/data: real operating data combined with a physics-based model.
- Surfaced by: D11 (OpenAlex query: DeepONet terms AND digital twin / virtual sensing / soft sensor / measured data terms).

**F25. Physics-informed Multi-fidelity Neural Network Framework for Virtual Sensing in Rotating Machinery (PI-DADON)**
- Link: https://doi.org/10.36001/phmconf.2025.v17i1.4331 ; journal follow-up https://doi.org/10.1016/j.ymssp.2026.114157 (title and metadata only)
- Authors: Seho Son, Dayeon Jeong, Kyung Ho Sun, Ki-Yong Oh
- Peer reviewed: yes (PHM Society conference 2025; Mechanical Systems and Signal Processing 2026). Access: abstract only for the conference paper. Code: not found.
- Summary: a physics-constrained GAN fuses low-fidelity FEM data with limited experimental measurements; a physics-informed domain-adversarial deep operator network is then trained to predict dynamic responses over a whole shaft at different rotating speeds. Whether a measured time history enters the branch, and the trunk input: not found.
- Task/data: virtual sensing; FEM plus real experimental measurements.
- Surfaced by: D11 (OpenAlex sensor / virtual-sensing query).

**F26. Fast and generalisable parameter-embedded neural operators for lithium-ion battery simulation**
- Link: https://doi.org/10.1016/j.egyai.2025.100647 ; https://arxiv.org/abs/2508.08087
- Authors: Amir Ali Panahi, Daniel Luder, Billy Wu, Gregory James Offer, Dirk Uwe Sauer, Weihan Li
- Peer reviewed: yes, Energy and AI, Dec 2025 (D11, OpenAlex).
- Access: full text (D15, arXiv HTML); abstract only in D10 and D11. Code "to be made available".
- Summary: benchmarks DeepONet, FNO and a parameter-embedded FNO as surrogates of the single-particle model driven by a current profile. Negative result for DeepONet under dynamic input signals: accurate for constant current (1.0% normalised L2) but 42% on pulse-train loads and voltage errors up to 300 mV for random-field currents, while FNO stays below 0.46% for all load families. The comparison is not data-matched (2,200 profiles for DeepONet versus 11,000 for FNO and 33,000 for PE-FNO).
- Network: DeepONet with identical ResNet branch and trunk (width 500, depth 11), p = 16 or 64; standard sum of products.
- Inputs -> outputs: branch = current profile plus concentration information (input dimension 95); trunk = (r, t) -> lithium concentration c(r, t).
- Task/data: simulated (PyBaMM).
- Surfaced by: D10 (arXiv Bayesian / time-series query), D11 (OpenAlex battery query; web search on state of charge), D15 (arXiv API all:deeponet).

**F27. DOPLAX: Unified Physics-Informed Framework via Operator Learning and Hopf-Lax Solver for Battery Health Estimation**
- Link: https://doi.org/10.5281/zenodo.23856629
- Authors: Sina Mohammadi, Ali Royat, Amirhossein Sedaghati, Mohammadhossein Rohban, Babak Khalaj
- Peer reviewed: no (Zenodo record, July 2026). Access: abstract only.
- Summary: couples a Hopf-Lax solver-style network, "DeepOPINN" (a DeepONet-backboned PINN) and a bagging fusion module; average RMSE and MAPE 14.2% and 18.2% lower than a PINN baseline. What the branch receives (per-cycle features versus usage history) and the trunk input: not found.
- Task/data: state-of-health estimation; real public cycling datasets (XJTU, TJU, MIT, HUST).
- Surfaced by: D11 (OpenAlex battery query).

**F28. TimeOperator: A Function-to-Function Approach to Time Series Modeling**
- Link: https://neurips.cc/virtual/2026/poster/155398 ; OpenReview forum https://openreview.net/forum?id=5xJlZgQDqJ
- Authors: SheoYon Jhin, B. Aditya Prakash, Noseong Park
- Peer reviewed: yes, NeurIPS 2026 main conference (poster). No arXiv or code link found.
- Access: abstract (NeurIPS page) + two official reviews (OpenReview API); no full text. The notes differ in status: D12 read the abstract and reviews; D15 lists TimeOperator only as an unverified lead. The D12 read is used here, and everything below is abstract- or review-level.
- Summary: argues that time-series foundation models learn fixed grid-to-grid maps tied to one output resolution and horizon. TimeOperator learns a sample-conditioned operator from the observed context to an output function that can be evaluated at any requested time; forecasting and imputation are the same operator with different query sets. Reported competitive with existing time-series foundation models.
- Network: per a reviewer, "a sample-conditioned function-to-function operator inspired by DeepONet's branch-trunk design: a branch encoder compresses the observed context into a global summary, and a multi-basis trunk evaluates context-adaptive temporal responses at user-specified query times". Reviews add: the branch is a patched Transformer encoder; the trunk is evaluated per query time through per-query cross-attention; a "hyper-trunk" makes trunk parameters depend on the context; FFT descriptors of the context feed a "spectral query"; four basis families (Fourier and wavelet are named).
- Inputs: the observed context window (discretised samples) into the branch; arbitrary query times into the trunk.
- Outputs: values of the series at the query times (future times = forecasting, in-window times = imputation); a linear head on the branch representation for classification.
- Task/data: zero-shot forecasting on GIFT-Eval (average rank 3.2 with 40M parameters, per a reviewer), cross-frequency and cross-horizon forecasting, imputation, UEA classification; real benchmark data plus a synthetic pre-training generator. ETT / Electricity / Weather / M4 are not mentioned in the material read.
- Reviewer criticism: no fixed-grid baseline with the same encoder and pre-training data, so "it is therefore unclear whether the cross-frequency improvements stem from the operator formulation itself"; per-query cross-attention may become a bottleneck; in the cross-frequency table "the only same-class comparators ... DeepONet and Fourier, are weak"; classification bypasses the trunk.
- Surfaced by: D12 (OpenReview API search on the term "deeponet", where a review note matched; title resolved by a web search on "TimeOperator" time series foundation model operator DeepONet branch trunk query times); D15 (unverified lead).
- D15's record (abstract only; web search on branch-trunk time-series foundation models): "compact branch-trunk backbone"; no arXiv record found by title search; whether the paper cites DeepONet is not stated on the poster page. D15 therefore lists it as an unverified lead; the DeepONet lineage rests on the reviewer text read by D12.

**F29. Physics-Informed Neural Operators with Multi-Method Explainability for Ocean Temperature Prediction**
- Link: https://openreview.net/forum?id=ZT9llBabR5
- Authors: Shivam Dubey
- Peer reviewed: workshop (venue string "XAI4Science Workshop 2026"; decision note not retrieved). Access: abstract only.
- Summary: compares DeepONet, physics-informed DeepONet, FNO and LSTM "for ocean temperature prediction from real Argo float measurements" with a heat-equation residual and 10-seed ensembles. "Physics-informed DeepONet achieves the best performance with 17.6% error reduction (RMSE: 0.718±0.026 °C vs. 0.871±0.051 °C, p<0.001)".
- Network, inputs, outputs: not given in the abstract; whether the input is a time history or a single profile is not stated (real-data regression, not confirmed forecasting).
- Task/data: real observational data (Argo floats).
- Surfaced by: D12 (OpenReview API term "deeponet").

**F30. Bridging the Sim-to-Real Gap in Humanoid Dynamics via Learned Nonlinear Operators (GAPONet / SimLifter)**
- Link: https://openreview.net/forum?id=Zi1oawm4cA
- Authors: Jieming Cui, Zhenghao Qi, Yutang Lin, Yifei Zhao, Yuntian Hu, Lei Kuang, Shuang Qiu, Ruihua Zhang, Bin He, Yixin Zhu
- Peer reviewed: workshop ("NeurIPS 2025 Workshop EWM"). Access: abstract only.
- Summary: introduces SimLifter (257,493 frames of real humanoid joint signals) and GAPONet, "based on Unstacked Deep Operator Network (DeepOnet) and Reinforcement Learning", which estimates the discrepancy between simulated and real executions of a policy; more than 40% average improvement in zero-shot motion tracking versus default PD control.
- Network, inputs, outputs: unstacked DeepONet; branch/trunk contents and the history encoding not stated.
- Task/data: control (not forecasting); real robot data + simulation.
- Surfaced by: D12 (OpenReview API term "deeponet").

**F31. Conditioned DeepONet with the Global CAMS Forecast for Multi-Station 72-Hour PM2.5 Prediction (C-DeepONet; thesis code)**
- Link: https://github.com/chuyu0988/conditioned-deeponet-cams-pm25 ; predecessor https://github.com/chuyu0988/pm25-72hr-forecast
- Authors: Yu-Tse Chu
- Peer reviewed: no. Master's thesis, National Chung Hsing University (Taiwan), 2026; known only through its code and data repositories (the thesis document was not located).
- Access: full code + data (READMEs read; model.py not read line by line).
- Summary: forecasts the next 72 hourly PM2.5 values at 74 Taiwanese stations from the past 24 hours of six observed variables, optionally conditioned on the global CAMS PM2.5 forecast for the target window. The largest gain came from adding the exogenous forecast to the branch, not from the architecture.
- Network: "A branch-trunk inner-product decoder: the branch maps the conditioning vector (observation history, station coordinates + learnable embedding, month, and optionally the CAMS forecast) to expansion coefficients; a learnable Fourier trunk produces a shared time basis over the 72-h horizon; a zero-initialised residual head applies a small per-sample correction." Branch input dimension 180 (observation only) or 252 (+ CAMS). Predecessor ("FEDONet" with a station embedding): branch 122-d input + 32-d station embedding + 2 temporal features -> 512 -> 256 -> 128 -> p; trunk Fourier features (m = 64) -> 128 -> p.
- Inputs: flattened 24 h x 6 variables (PM2.5, wind U/V, wind speed, RH, temperature) + station lat/lon + learnable station embedding + month sin/cos (+ a 72-value CAMS forecast vector) into the branch; lead time over the 72-h horizon into the Fourier trunk. No sequence model.
- Outputs: 72 hourly PM2.5 values (direct multi-step).
- Task/data: forecasting; real (Taiwan air-quality station observations 2018-2024 for training, Jan-Nov 2025 for testing; missing cells filled by FPCA; Copernicus CAMS forecasts). Pooled RMSE averaged over 72 h (µg/m³): persistence 9.42, climatology 8.43, observation-only C-DeepONet 7.35, reproduced CNN with PM2.5 + CAMS 6.92, C-DeepONet with PM2.5 + CAMS 6.62, best C-DeepONet 6.54. The README stresses that the published WRF-CMAQ + CNN reference (6.88) is "not a like-for-like comparison".
- Surfaced by: D12 (GitHub API queries deeponet+forecasting and deeponet+forecast).

**F32. DeepONet-Weather-Forecasting (code only, no paper)**
- Link: https://github.com/lix7751/DeepONet-Weather-Forecasting
- Authors: Xin Ming Li, Zian Wang (course project, University of Waterloo, Fall 2024). Peer reviewed: no. Access: full code (README read).
- Summary: next-day mean-temperature forecasting from the previous 30 days, comparing two DeepONet implementations with a CNN, a ResNet and a fully connected net. Validation MSE (z-scored): DeepONet (PyTorch) 0.133, FCN 0.136, ResNet 0.154, CNN 0.182, DeepONet (DeepXDE) 0.208; the authors note "the advantage is small".
- Network: branch MLP 60 -> 64 -> 64, trunk MLP 1 -> 64 -> 64; element-wise product + linear layer (PyTorch) or dot product (DeepXDE).
- Inputs -> outputs: "The branch net receives the 30 dates and 30 temperatures (60 inputs). The trunk net receives the target date." -> next-day mean temperature (single step).
- Task/data: forecasting; real (Environment and Climate Change Canada daily observations, Kitchener/Waterloo, 2010-2024).
- Surfaced by: D12 (GitHub API queries deeponet+weather, deeponet+forecasting).

**F33. deeponet-irrigation-gpu (code only, no paper; negative result)**
- Link: https://github.com/JustARandomBadDev/deeponet-irrigation-gpu
- Authors: not stated. Peer reviewed: no. Access: full code and experiment notes.
- Summary: soil-moisture forecasting for precision irrigation. Test RMSE: persistence 1.0489, residual MLP 0.9478, residual DeepONet 1.2112. The DeepONet beats persistence at 1 and 3 hours but is worse from 6 hours on and worse than the MLP at every horizon; seed sensitivity was notable (1.1202 ± 0.1025).
- Network: branch MLP 723 -> 256 -> 128 -> 64; trunk MLP (horizon/24) -> 64 -> 64 -> 64; dot product plus bias gives a normalised residual added to the current moisture; about 235,000 parameters.
- Inputs: previous 24 hours at 10-minute resolution (144 steps x 5 variables) plus three moisture trends, flattened (723 values) into the branch; lead time into the trunk. No future weather or irrigation.
- Outputs: soil moisture at 1, 3, 6, 12 and 24 hours.
- Task/data: forecasting; real (Arnesano v2 dataset, Mendeley Data DOI 10.17632/c837v6p8ph.2; chronological 70/15/15 split).
- Surfaced by: D12 (GitHub API README search: deeponet time series forecasting).

**F34. AIHydroPoints.jl (code only, no paper)**
- Link: https://github.com/Deltares-research/AIHydroPoints.jl
- Authors: Deltares (individuals not stated). Peer reviewed: no. Access: README.
- Summary: "A series approach to forecasting tides and storm-surges": a stateless Julia model with interchangeable modules, including DeepONetTideModel.jl ("DeepONet branch/trunk architecture"), DeepONetWaveModel.jl ("Conv branch + dot-product station merge") and AttentionSurgeModel.jl ("Transformer branch + dense trunk + graph adjacency"), next to linear, dense and Conv1D baselines.
- Inputs -> outputs: lagged wind stress / pressure / wind speed at a few locations (and tidal phases) into the branch; station identity (one-hot) on the other side -> tide, surge and wave time series per station.
- Task/data: ERA5 reanalysis and DCSM-FM hydrodynamic model output. No accuracy numbers in the README section read.
- Surfaced by: D12 (GitHub API README search).

**F35. Other code-only repositories with DeepONets on sequences (D12; READMEs only, architectures not inspected unless stated)**
- ADevisha/STOCK-PREDICTION-USING-DEEPONET, https://github.com/ADevisha/STOCK-PREDICTION-USING-DEEPONET: four notebooks (AAPL, AMZN, MSFT, TSLA) for stock-price prediction "of historical stock values using deep operator neural network"; real data; code only, no paper; notebooks not opened.
- gggg8657/battery-rul, https://github.com/gggg8657/battery-rul: a single-particle-model inverse recovers physical parameters, then a "protocol-conditioned DeepONet" (branch: parameters + charge-protocol features; trunk: Fourier-encoded cycle index) outputs the capacity trajectory; the branch takes fitted parameters, not a raw history; open cycling datasets; code only.
- AAperghis/thesis_pilot_tests, https://github.com/AAperghis/thesis_pilot_tests: pilot tests for an MSc thesis literature review on probabilistic forecasting of dynamic positioning: DeepONet versus a latent SDE on synthetic vessel data; code only.

**F36. Continuous Horizon Forecasting (CH strategy)** (a branch-trunk forecaster under another name)
- Link: https://arxiv.org/abs/2611.13228
- Authors: Malcolm Wolff, Elliott Zackrone, Souhaib Ben Taieb, Michael W. Mahoney, Kin G. Olivares
- Peer reviewed: no. arXiv preprint (9 November 2026); the comment field says "International Journal of Forecasting (Work in progress paper)".
- Access: full text. Upgraded in round four by D17: the arXiv PDF was read with its text extracted locally, which recovered Table 3 and Appendix tables I.16 and I.17 (they do not render in the arXiv HTML). No code link in the PDF.
- Summary: treats multi-horizon forecasting as learning a continuous operator in which the forecast horizon is a query variable rather than a fixed output index, with a universal operator approximation theorem and a bias-variance argument for lower estimation variance than discrete direct / multi-step strategies. It allows parallel inference, querying selected horizons and interpolation or extrapolation to unseen horizons. DeepONet-inspired under another name: the paper says its decoder is "similar to" the branch-trunk design of DeepONet and that "The CH decoder is the branch-trunk expansion"; "DeepONet" is not in the title or abstract, which is why earlier sweeps missed it.
- Network: forecast g(h | y) = sum over k of theta_k(y) * phi_k(h), K = 16 basis functions by default. Branch role: a sequence encoder maps the history to the coefficients; four encoders are tested (CNN, LSTM, Transformer with patching, S4 state-space model). Trunk role: horizon basis functions built from linear and quadratic terms in h/H, Fourier terms with fixed or learnable frequencies, and a learned embedding table linearly interpolated in h. The basis does not depend on the history, so it can be cached; non-separable variants gate the basis with the encoder state. Dot product.
- Inputs: the observed series history up to time t into the encoder (context length for the M-series not found in the main text or Appendices G and H; the 16-observation context applies only to the Gaussian-process simulation); the horizon h (any real value) into the basis. Training drops each horizon with probability 0.2. The M-series models use a learned embedding-table horizon basis with K = 16 plus a constant basis function. Horizons H per group: Monthly 18, Quarterly 8, Yearly 6, M3 Other 8, M4 Hourly 48, M4 Daily 14, M4 Weekly 13; the last 3H observations of each series are held out (H validation, 2H test). Encoder dimension 128 or 256; Transformer patch lengths {1, 8, 32, 96} with 4 heads; parameter counts are matched between strategies (for example LSTM CH 78,482 versus MS 77,865; Transformer CH 81,746 versus MS 80,868).
- Outputs: multi-horizon forecasts in one pass at any queried horizon; quantile outputs with pinball loss in the simulation study.
- Task/data: forecasting; real (16 datasets from M1, M3, M4 and Tourism, more than 100,000 series; temporal cross-validation) plus a Gaussian-process simulation.
- Results: baselines are the same encoder with different output strategies (multi-step MS, direct DIR, recurrent REC) at matched parameter counts, plus ETS and ARIMA. CH has lower relative average RMSE than MS in 40 of 64 encoder-frequency pairs (mean improvement 2.6%) and than REC in 58 of 64 (mean 19%). On M4 Hourly CH wins every pair (reductions of 38% with a CNN encoder and 49% with a Transformer); on M4 Daily MS is better in all four pairs; CH wins 14 of 16 monthly pairs.
- Per-encoder results, added in round four (Table 3, relAvgRMSE relative to Naive, mean of 5 runs, lower is better; CH values for LSTM / CNN / Transformer / S4, then ETS, ARIMA) ([arXiv PDF 2611.13228](https://arxiv.org/pdf/2611.13228)): M1 Monthly 0.8098 / 0.8226 / 0.9022 / 0.8705, 0.7347, 0.7625; M1 Quarterly 0.9305 / 0.9185 / 1.0004 / 0.9160, 0.8998, 0.9071; M1 Yearly 0.8426 / 0.8014 / 0.6896 / 0.7384, 0.7854, 0.7696; M3 Other 0.2348 / 0.1844 / 0.2507 / 0.1870, 0.7146, 0.7259; M3 Monthly 0.6973 / 0.7222 / 0.7618 / 0.7115, 0.8380, 0.8490; M3 Quarterly 0.7962 / 0.7849 / 0.8780 / 0.7561, 0.9206, 0.9279; M3 Yearly 0.8879 / 0.8230 / 0.8685 / 0.7996, 0.9678, 1.0116; M4 Hourly 0.1719 / 0.2850 / 0.2471 / 0.2698, 0.4158, 0.1987; M4 Daily 0.8362 / 0.8344 / 0.8687 / 0.8178, 0.9815, 0.9879; M4 Weekly 0.7839 / 0.7662 / 0.8286 / 0.8055, 0.9507, 0.9032; M4 Monthly 0.7114 / 0.7278 / 0.7198 / 0.7054, 0.8802, 0.8904; M4 Quarterly 0.7426 / 0.7349 / 0.8274 / 0.7580, 0.8714, 0.9143; M4 Yearly 0.8034 / 0.7515 / 0.7566 / 0.7183, 0.8758, 0.9376; Tourism Monthly 0.5856 / 0.6533 / 0.8286 / 0.6790, 0.4476, 0.5026; Tourism Quarterly 0.6702 / 0.6304 / 0.8464 / 0.6389, 0.6395, 0.7091; Tourism Yearly 1.0035 / 0.8991 / 0.9138 / 0.9562, 0.8924, 1.0213. The three Tourism rows follow the printed order of the PDF text layer.
- Comparison with ETS / ARIMA is **metric-dependent**. By relAvgRMSE, the best-encoder CH model beats the better of ETS and ARIMA on 12 of 16 groups and loses on 4, all small datasets (M1 Monthly 0.8098 versus 0.7347; M1 Quarterly 0.9160 versus 0.8998; Tourism Monthly 0.5856 versus 0.4476; Tourism Yearly 0.8991 versus 0.8924); this is the D17 reader's count from Table 3. MASE (Table I.17) tracks Table 3 closely (for example M4 Monthly CH 0.6707 / 0.6857 / 0.6821 / 0.6589 against ETS 0.8897 and ARIMA 0.9006). By sMAPE (Table I.16) the picture reverses on M4: ETS or ARIMA has the lowest sMAPE on Hourly (ARIMA 0.1426 versus best CH 0.2084), Daily, Weekly, Monthly (ETS 0.1321 versus best CH 0.1357) and Quarterly, and CH (Transformer, 0.1466) is ahead only on Yearly. Do not state that the branch-trunk model beats statistical baselines on M4 without naming the metric.
- Encoder ranking (D17 reader's count from Table 3): by relAvgRMSE the best CH encoder is LSTM on 4 groups, CNN on 5, S4 on 6 and Transformer on 1 (M1 Yearly). No single encoder dominates as the branch, and the Transformer branch is the weakest overall.
- **Anomalous LSTM sMAPE columns, not to be quoted**: in Table I.16 the LSTM columns for CH, MS and REC show sMAPE values several times larger than every other column, with large standard deviations, although the same LSTM models have the best or near-best relAvgRMSE and MASE; the paper does not comment. The D17 reader treats this as a probable evaluation or scaling artefact in a work-in-progress preprint.
- Not in the paper: N-BEATS, N-HiTS, ESRNN or other published M4 neural results, and the official M4 metric (OWA); the only external baselines are ETS, ARIMA and Naive.
- Surfaced by: D13 (OpenAlex body-text call fulltext.search:(deeponet OR "deep operator network") AND "electricity price", then read at arXiv); D17 (table upgrade from the arXiv PDF).

**F37. More Sensors Only One Field: Rethinking Continual Spatio-Temporal Forecasting (STFO)** (DeepONet as a baseline on real sensor streams)
- Link: https://arxiv.org/abs/2609.31325
- Authors: Lewei Xie, Haoyu Zhang, Jiajun Zhou, Yulong Chen, Guanxing Chen, Yu-An Huang, Hau-San Wong, Yifan Zhang, Zhi-An Huang
- Peer reviewed: no (preprint, 25 Sep 2026).
- Access: full text + code (https://github.com/Xielewei/Spatio-Temporal-Field-Operator), upgraded in round four by D17 from a partial read: the arXiv PDF including Appendices D, F and G and the full Table 1 were read, and the repository page was opened. The repository contains only STFO code; no DeepONet baseline code or config is visible on the repository page.
- Summary: not a DeepONet variant: a Spatio-Temporal Field Operator (sensor-to-latent-grid encoder + FNO-style spectral propagation) for forecasting on sensor networks that grow over time. Included because it reports DeepONet numbers on real forecasting benchmarks next to graph, transformer, continual-learning and online-adaptation baselines.
- DeepONet baseline: **no configuration is documented**. Appendix F gives only a two-sentence description ("the branch encodes the input function, while the trunk encodes the query coordinate") and the statement that DeepONet and FNO "are trained on fixed meshes and serve as operator baselines". No layer sizes, widths, branch or trunk input definition, or optimizer settings appear anywhere in the paper. Inference, flagged as inference by D17: because the operator baselines are trained on fixed meshes while the sensor set grows, the DeepONet is most likely a per-period model with a fixed sensor layout; how new sensors were handled is not stated.
- Inputs -> outputs: history window from all current sensors -> forecasts evaluated at horizons 3, 6 and 12 steps and averaged over 12. The paper only uses the symbol T_h for the lookback; the repository README states 12 history steps and 12 forecast steps (taken from a page summary, not quoted from the paper).
- Task/data: forecasting; real (PEMS-Stream, 655 to 871 traffic sensors over seven yearly periods; CA-Stream, 480 to 1,698 sensors over four monthly periods; AIR-Stream, 1,087 to 1,202 air-quality stations over four yearly periods). Protocol follows the stream construction of the STBP benchmark (https://github.com/Aoyu-Liu/STBP). Mean of three seeds.
- Results (Table 1, average MAE over 12 horizons, PEMS-Stream / CA-Stream / AIR-Stream) ([arXiv PDF 2609.31325](https://arxiv.org/pdf/2609.31325)): GWNet 19.87 / 23.73 / 29.66; STID 26.07 / 29.71 / 33.23; iTransformer 21.60 / 25.34 / 25.53; **DeepONet 13.96 / 16.80 / 20.78**; FNO 14.68 / 17.25 / 20.37; TrafficStream 16.95 / 21.09 / 24.58; STKEC 16.96 / 21.09 / 24.63; PECPM 16.86 / 21.04 / 24.60; STRAP 15.47 / 18.51 / 21.41; EAC 15.67 / 20.20 / 24.21; EVOLVE 15.50 / 18.85 / 21.25; DOL 12.33 / 15.30 / 20.13; ST-TTC 14.47 / 17.50 / 21.27; STFO-Small 12.11 / 15.23 / 20.01; STFO-Medium 11.61 / 14.97 / 19.99; STFO-Large 11.30 / 14.58 / 20.06. DeepONet per horizon (3 / 6 / 12): PEMS-Stream 12.25 / 13.72 / 16.90; CA-Stream 14.87 / 16.60 / 20.00; AIR-Stream 16.47 / 22.18 / 26.16. DeepONet average RMSE 22.78 / 27.80 / 33.98 and MAPE 24.61% / 17.46% / 29.09%.
- DeepONet's rank (D17 reader's reading of Table 1): by average MAE it is the second-best of 13 baselines on both traffic streams, behind only the online-adaptation method DOL (5th of 16 methods), and third of 13 on AIR-Stream, behind DOL and FNO (6th of 16). It beats GWNet, STID and iTransformer on all three streams by 4.8 to 12.9 MAE points. The good MAE rank does not carry over to MAPE on PEMS-Stream, where DeepONet (24.61%) is worse than every continual-learning baseline (20.05 to 21.73%). STFO-Large beats DeepONet in 27 of 27 paired entries on MAE and RMSE and 26 of 27 on MAPE (Wilcoxon signed-rank with Holm correction, all p < 0.0001); its improvement in average MAE is 19.1% (PEMS), 13.2% (CA) and 3.5% (AIR) by the reader's arithmetic.
- Not recovered: the "Mean %" column of Table 4 and the DeepONet values in the memory / time figure (misaligned in the text extraction).
- Surfaced by: D13 (OpenAlex body-text call with the traffic domain group; confirmed by a web search on "DeepONet" baseline "PEMS" OR "METR-LA" OR "PEMS-BAY"); D17 (appendix and table upgrade from the arXiv PDF and the GitHub page).

**F38. Reconstruction of 4D Mitral Regurgitation Hemodynamics from Sparse Planar Data using Deep Operator Networks with Test-Time Adaptation**
- Link: https://arxiv.org/abs/2609.20857
- Authors: Jakob Marcel Hoffmann, Yosuke Hasegawa, Alexander Stroh
- Peer reviewed: no (preprint, Sep 2026). Access: full text (first 100k characters); no code.
- Summary: a DeepONet pretrained on URANS simulations reconstructs transient 3-D flow from one planar velocity slice, then is fine-tuned at test time on the target case's sparse PIV plane and two pressure traces. Stated negative result: adaptation fixes the flow in the observed plane but not the volume (error against PIV grows from 24.6% at 2 mm to 52.6% at 6 mm from the plane).
- Network: branch and trunk MLPs, 9 hidden layers x 640; element-wise product then a linear layer; about 21.1M parameters.
- Inputs -> outputs: one masked planar velocity snapshot at a single time step (no history) in the branch; (x, y, z, t) in the trunk -> velocity, pressure, eddy viscosity.
- Task/data: reconstruction; simulated pretraining; real in-vitro PIV for adaptation and evaluation.
- Surfaced by: D15 (arXiv API abs:"deep operator network").

**F39. Experimental validation of a fast control-oriented, physics-informed surrogate model for plasma equilibrium reconstruction in the TCV tokamak**
- Link: https://arxiv.org/abs/2606.09487
- Authors: M. Grandin, A. Mele, C. Galperti, D. Gonzales Castineiras, C. Heiss, A. Cenedese, the TCV team, the EUROfusion Tokamak Exploitation team
- Peer reviewed: yes per the arXiv comment (accepted at IEEE CDC 2026). Access: full text + code (https://github.com/matgrand/liuqe-nn).
- Summary: a branch/trunk network (citing Lu et al. and Chen and Chen) replaces an equilibrium reconstruction code, trained on about 10,000 real TCV discharges and compiled into the real-time control system; inference in 78 or 20 microseconds; flux error 1.07 mWb versus 6.81 mWb for the real-time reference code on 14 unseen shots. State estimation, not forecasting.
- Network: single-layer MLP branch and trunk; element-wise product followed by a shallow head; embedding sizes 32 or 16; physics through automatic differentiation of the flux map.
- Inputs -> outputs: 134 instantaneous magnetic measurements (no time history) in the branch; (r, z) in the trunk -> poloidal flux.
- Task/data: real (TCV shots Dec 2022 to Nov 2025; split by shot); deployed passively in real time.
- Surfaced by: D15 (arXiv API abs:branch AND abs:trunk AND abs:operator).

**F40. DeepONet-accelerated Bayesian inversion for moving boundary problems**
- Link: https://arxiv.org/abs/2512.20268
- Authors: M. A. Iglesias, M. E. Causon, M. Y. Matveev, A. Endruweit, M. V. Tretyakov
- Peer reviewed: no (preprint, Dec 2025). Access: full text (first 100k of 209k characters; training details and the laboratory results not read); no code.
- Summary: a DeepONet emulates resin flow with a moving front and replaces the solver inside Ensemble Kalman Inversion, which assimilates pressure-sensor time series. The sensor series are not network inputs; they are the data matched by the inversion.
- Network: two-part branch (U-Net encoder over material fields; MLP over scalars) multiplied to a gating vector that modulates every trunk layer FiLM-style; trunk on Fourier-embedded (x, y, t); two heads.
- Inputs -> outputs: material fields and scalars; space-time coordinate -> pressure and a filling factor.
- Task/data: simulated training data; real laboratory sensor data for the inversion (details not read).
- Surfaced by: D15 (arXiv API all:deeponet).

**F41. Learning Neural Operators from Partial Observations via Latent Autoregressive Modeling (LANO)** (autoregressive MIONet as a baseline on ERA5)
- Link: https://arxiv.org/abs/2601.15547
- Authors: Jingren Hou, Hong Wang, Pengyu Xu, Chang Gao, Huafeng Liu, Liping Jing
- Peer reviewed: not stated (preprint, Jan 2026). Access: full text + code (https://github.com/Kingyum-Hou/LANO).
- Summary: LANO itself is a latent autoregressive attention operator, not a DeepONet. Negative result for the DeepONet-family baseline: an autoregressive MIONet performs worst in most settings, including on ERA5 (relative L2 0.0487 versus 0.0122 for LANO at 5% missing) and Navier-Stokes (0.566 versus 0.127). Baseline configuration not found.
- Inputs -> outputs: last T partially observed frames with a mask -> next full frame.
- Task/data: ERA5 reanalysis and simulated PDE sets.
- Surfaced by: D15 (web search on DeepONet forecasting hydrology / weather; not returned by the arXiv "deeponet" queries because DeepONet is absent from the abstract).

**F42. Validation-Gated Multi-Agent Governance for Online Adaptation of Thermal-Hydraulic Surrogate Models under Operating-Regime Shift**
- Link: https://arxiv.org/abs/2606.03321
- Authors: Doyeong Lim, Seungyoon Lee, In Cheol Bang
- Peer reviewed: no (preprint, June 2026). Access: full text; no code.
- Summary: seven surrogate families (LSTM, GRU, Transformer, neural ODE, GNN, DeepONet, temporal FNO) were screened by blocked cross-validation for forecasting an experimental thermal-hydraulic loop; the temporal FNO was selected. Negative result: DeepONet was not retained; its score is shown only in a figure, and its configuration is not described.
- Inputs -> outputs: 60 s multivariate history at 1 Hz (60 x 105 channels) -> next 10 s trajectory of 77 targets.
- Task/data: forecasting; real experimental data (URI-LO loop at UNIST).
- Surfaced by: D15 (arXiv API abs:"neural operator" AND abs:"history").

**F43. Physics-Informed Neural Network Digital Twin for Dynamic Tray-Wise Modeling of Distillation Columns under Transient Operating Conditions** (DeepONet as a time-series baseline)
- Link: https://arxiv.org/abs/2603.24644
- Authors: Debadutta Patra, Ayush Bardhan Tripathy, Soumya Ranjan Sahu, Sucheta Panda
- Peer reviewed: no (preprint, March 2026). Access: full text; no code.
- Summary: on 961 timestamped records, DeepONet is the best purely data-driven baseline (RMSE 0.00226 versus Transformer 0.00258, GRU 0.00281, MLP 0.00295, LSTM 0.00366); the proposed PINN reaches 0.00143. The text inconsistently names the Transformer as the best baseline. DeepONet configuration not described.
- Inputs -> outputs: 16 sensor streams -> mole fraction and tray profiles.
- Task/data: simulated (Aspen HYSYS with added noise).
- Surfaced by: D15 (arXiv API all:deeponet).

**F44. Physics-informed neural network surrogate modeling of single particle model for lithium-ion batteries**
- Link: https://arxiv.org/abs/2601.01466
- Authors: Yi Zhuang, Yusheng Zheng, Yunhong Che, Remus Teodorescu
- Peer reviewed: no (preprint, Jan 2026). Access: abstract only.
- Summary: benchmarks two conventional PINNs and a DeepONet-based PINN under various current conditions; conventional PINNs fail under highly dynamic currents, while a Fourier-enhanced DeepONet generalises best. Network, inputs, outputs: not found; whether a current-history branch is used is unverified.
- Task/data: simulated (not stated otherwise).
- Surfaced by: D15 (arXiv API all:deeponet).

**F45. STONet: A Neural-Operator-Driven Spatio-temporal Network** (new in round four; a DeepONet-inspired forecaster under another name)
- Link: https://arxiv.org/abs/2204.08414 (v2, 21 Apr 2022); PDF https://arxiv.org/pdf/2204.08414v2
- Authors: Haitao Lin, Guojiang Zhao, Lirong Wu, Stan Z. Li
- Peer reviewed: no published venue found (arXiv preprint, cs.LG, 2022; the PDF carries no venue line; not searched beyond arXiv). D19 separately lists an unread IEEE Xplore record with a similar name, "STONet: A Neural-Operator-Based Spatio-Temporal Forecasting Network for Weather Prediction" (document 11803050, no HTML body); whether that is a published version of this paper was not established.
- Access: full text (arXiv PDF v2, text extracted locally). Code link: not found in the PDF.
- Summary: a spatio-temporal forecaster for physical quantities sampled at irregular points. A multipole graph-kernel (graph neural operator) encoder turns the history at each time step into representation functions; a "Deep Operator Decoder" generates predictions at any future time and any spatial point. Claims spatially inductive forecasting (unseen nodes) and temporally irregular forecasting (missing output timestamps). DeepONet-inspired under another name: "Following DEEPONET (Lu et al., 2021), we first put the target points (x, t) into a feed-forward network called Trunk net" and feeds "all the obtained past representations" into "the other network called Branch net"; "DeepONet" is not in the title or abstract. Not to be confused with R7 (STONe) ([arXiv PDF](https://arxiv.org/pdf/2204.08414v2)).
- Network: encoder (before the branch) = multipole graph kernel network applied per input timestamp. Trunk = MLP on the query point (x, t). Branch, plain version = MLP over all past representations at all (node, time) pairs; branch, revised version used in the model ("AGGBr") = aggregates messages from the neighbours' past representations with weights produced by a feed-forward network of relative location and time, so that new nodes can be added and the parameter count does not grow with the number of nodes. Fusion: product of the trunk and branch outputs followed by a linear transformation. A reconstruction loss on the encoder output is added to the forecasting loss. No RNN or attention over time in the main model; time enters as a trunk coordinate and as relative time in the branch aggregation. Several decoders are stacked for different forecast terms.
- Inputs: 12 past time steps of one variable (two for wind) at all nodes go to the encoder and then the branch; the query (x, t) goes to the trunk.
- Outputs: 12 future steps ("All the evaluation tasks are 12-to-12 auto-regressive forecasting, where the input and forecasting sequence length are all set as 12"), queried by time coordinate.
- Task/data: forecasting. Solar Energy (real; 137 nodes, 5 min); four fields taken from the WeatherBench data of Rasp et al. 2020 (Temperature, Humidity, Cloud cover, Wind component; 2,048 nodes on the sphere, hourly; the reading that this is the 32 x 64 grid is the D17 reader's inference from the node count); Wave (simulated, 512 nodes).
- Results (Table 3, MAE / RMSE, STONet versus best baseline; mean over 5 seeds): Temperature (K) 0.8972 / 1.4963 versus CLCRN 1.1688 / 1.8825; Humidity 0.4273 / 0.6584 versus CLCRN 0.4531 / 0.7078; Cloud cover 1.4933 / 2.4142 versus CLCRN 1.4906 / 2.4559 (second place on MAE); Wind component (m/s) 1.2192 / 1.9774 versus CLCRN 1.3260 / 2.1292; Solar Energy (MW) 0.8699 / 2.1533 versus GCGRU 1.0661 / 2.6303; Wave 3.1959 / 5.2201 versus GCGRU 3.5617 / 5.6927 (x 10^-4). STONet ranks first on 11 of 12 dataset-metric pairs. Baselines are eight graph spatio-temporal models (TGCN, STGCN, MSTGCN, ASTGCN, GCGRU, DCRNN, AGCRN, CLCRN); **no plain DeepONet or FNO baseline**. Inductive test on unseen nodes: the paper states the deviation stays below 4%; the per-dataset rows of that table could not be recovered reliably.
- Surfaced by: D17 (WebSearch query `"DeepONet" baseline spatio-temporal forecasting "PEMS" OR "LargeST" OR "KnowAir" OR "air quality" irregular sensors neural operator comparison`, then read at https://arxiv.org/pdf/2204.08414v2; the intended OpenAlex body-text call for WeatherBench / ERA5 returned HTTP 429).

### 12. Surveys and benchmarks consulted for a taxonomy

No dedicated survey of DeepONets for sequential or history inputs was found. Records (all surfaced by D7): "Operator Learning: Algorithms and Analysis", Kovachki, Lanthaler, Stuart, arXiv 2402.15715 (abstract only; no temporal taxonomy in the abstract) ([arXiv](https://arxiv.org/abs/2402.15715)); "Architectures, variants, and performance of neural operators: A comparative review", Neurocomputing 2025, DOI 10.1016/j.neucom.2025.130518 (authors not retrieved; search snippet only; architecture taxonomy) ([ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0925231225011907)); "Physics-Informed Neural Networks and Neural Operators for Parametric PDEs", Zhuo Zhang, Xiong Xiong, Sen Zhang, Yuan Zhao, Xi Yang, arXiv 2511.04576 (abstract only) ([arXiv](https://arxiv.org/abs/2511.04576)); "Physics-Informed Deep Neural Operator Networks", Goswami et al., arXiv 2207.05748 (search snippet only) ([arXiv](https://arxiv.org/pdf/2207.05748)); and "A comprehensive comparison of neural operators for 3D industry-scale engineering designs", Weiheng Zhong, Qibang Liu, Diab Abueidda, Seid Koric, Hadi Meidani, arXiv 2510.05995 (full text; code https://github.com/WeihengZ/FC4NO), whose only temporal branch-trunk variants are S-DeepONet and S-NOT ([arXiv](https://arxiv.org/html/2510.05995v1)). The benchmark with a DeepONet forecaster is H1. A further survey-type comparison, "A comprehensive and fair comparison of two neural operators (with practical extensions) based on FAIR data" (Lu Lu et al., arXiv 2111.05512, CMAME 2022 per search, abstract only, surfaced by D6), is the attributed source of POD-DeepONet, in which precomputed POD modes replace the trunk; its other input-side extensions are [background, not re-verified] ([arXiv](https://arxiv.org/abs/2111.05512v1)).

Round three (D15) checked three further survey-type papers, and none classifies DeepONets by how they ingest history. "Learning PDE Solvers with Physics and Data: A Unifying View of Physics-Informed Neural Networks and Neural Operators" (Dai, Chen, Wang, Jia, Xie, Kumar, Yu; arXiv 2601.14517; first 100k of 150k characters read; a search snippet says it also appeared in the IJCAI-26 Survey Track, not verified) has no taxonomy axis for time; time appears only as a "temporal horizon" workflow attribute and as the risk of "long-horizon error accumulation in dynamical rollouts" ([arXiv](https://arxiv.org/html/2601.14517)). "From Theory to Application: A Practical Introduction to Neural Operators in Scientific Computing" (Prashant K. Jha; arXiv 2503.05598; Mathematics, DOI 10.3390/math14132421) covers only steady parametric PDEs in the part read ([arXiv](https://arxiv.org/html/2503.05598)). "AI Meets Plasticity: A Comprehensive Survey" (Bakhshan, Farshbaf, Ramirez Machado, Rastellini Canela, Carbonell; arXiv 2602.01215) separates RNN/LSTM/GRU and transformers from neural operators, describes the DeepONet trunk as encoding "space or time", does not mention S-DeepONet, and assigns history dependence to other operators (an FNO-backbone model with self-attention over stress-strain history segments, and a recurrent neural operator) ([arXiv](https://arxiv.org/html/2602.01215)). The hyperparameter study T41 and the benchmarks T33 and T34 are homed in section 7.

## Title-only and unverified leads (not to be cited for technical claims)

Everything in this section exists as a bibliographic record or a search-result hit, but nobody on the research team read an abstract or body that supports a technical description. Architecture, inputs, outputs and data are "not found" unless a clause says otherwise.

### Title or metadata only, peer-reviewed records with DOIs (from D3, D8, D9)

| Title | Authors; venue; link | What the notes can say | Direction |
|---|---|---|---|
| Recursive DeepONet for surrogate modelling of nonlinear dynamics and its application in real-time hybrid simulation | Chen Zeng, Wei Guo, Shipan Zhang, Chongjian He, Ping Shao, Yi Sun, Pengcheng Liao; Engineering Structures 338 (2025) 120621; https://doi.org/10.1016/j.engstruct.2025.120621 | Metadata only; no abstract available | D3 (citations of T2), D8 |
| Very short-term forecasting of ship multidimensional motion using two coupled models based on deep operator networks | J. Z. Zhao, Yong Sheng Zhao (as indexed); Ocean Engineering 2024/2025; https://doi.org/10.1016/j.oceaneng.2024.120044 | Cites Lu et al. and MIONet; multiple-input formulation likely but unconfirmed | D8, D9 |
| A deep neural network for operator learning enhanced by attention and gating mechanisms for long-time forecasting of tumor growth | Qijing Chen, He Li, Xiaoning Zheng; Engineering with Computers 2024; https://doi.org/10.1007/s00366-024-02003-0 | Cites S-DeepONet, Wang & Perdikaris, Michałowska et al., DeepGraphONet; a machine summary mentions "sequential observations of tumor morphology" | D8 |
| A novel ESN-DeepONet and kriging double layer model for time-dependent reliability analysis with random process | Haolin Zhang, Linfang Qian, Longmiao Chen, Taisu Liu, Weiwei Chen, Liu Yang; Probabilistic Engineering Mechanics 2026; https://doi.org/10.1016/j.probengmech.2026.103894 | The only echo-state-network + DeepONet record found; where the ESN sits is not found. Re-tried in round three (D11, D14): Crossref, Semantic Scholar and OpenAlex return no abstract and the work is closed access; the Crossref reference list cites Causality-DeepONet, Causal-DeepONet, Conformalized-DeepONet and an LSTM ensemble reliability paper | D8, D9 |
| Surrogate modeling for three-phase flow in porous media based on a temporal-attention-enhanced multiple-input operator network | first author not rendered, Detang Lu; Journal of Hydrology 2026; https://doi.org/10.1016/j.jhydrol.2026.135174 | Title only | D8 |
| API-DONet: A knowledge-guided deep neural operator network for flood forecasting | Jiru Zhang, Jun Feng, Pingping Shao, Yang Liu, Aizhong Hou; Information Processing & Management 2026; https://doi.org/10.1016/j.ipm.2026.104693 | Cites S-DeepONet and Wang & Perdikaris; "API" probably antecedent precipitation index (inference) | D8 |
| Respecting causality segmental time-domain training accelerates physics-informed DeepONet on time-dependent PDEs | Andong Cong et al.; Neurocomputing 2026; https://doi.org/10.1016/j.neucom.2026.133915 | Causal training by time segments (title) | D8 |
| A deep spatio-temporal Graph Attention Network to learn nonlinear operators for traffic prediction | Hao Tong, Qi Ai; Physica A 2026; https://doi.org/10.1016/j.physa.2026.131741 | Cites DeepONet-Grid-UQ and DeepGraphONet; real traffic data plausible, not confirmed | D8 |
| Multiple-input operator network prediction method for nonlinear wave energy converter | Qi Zhang, Haicheng Zhang, Xin Zhao, Jun Ding, Daolin Xu; Ocean Engineering 2024/2025; https://doi.org/10.1016/j.oceaneng.2024.120106 | Same group as F5 | D8 |
| Real-time surrogate model of vehicle-bridge interaction using a multiple-input neural operator; and Physics-informed neural operator for forecasting vehicle-induced bridge vibration trajectories | Rongxiu Chen, Chul-Woo Kim, Jiaji Wang; Automation in Construction 2025, https://doi.org/10.1016/j.autcon.2025.106576; Engineering Applications of Artificial Intelligence 2026, https://doi.org/10.1016/j.engappai.2026.114708 | Abstracts read on the Kyoto University repository record pages in round four (D16). The accepted manuscripts are **under embargo until 2027-10-07** (http://hdl.handle.net/2433/300852) **and 2028-07-15** (http://hdl.handle.net/2433/300835); this explains the 401 responses seen in D14, so the two records are reclassified as embargoed, not bot-blocked. First paper: the framework is named "TFNO" and predicts deflections of two bridges under random vehicle parameters and damage scenarios, with transfer learning; simulated (finite element). Second paper: a physics-informed neural operator with a loss embedding vehicle-bridge-interaction physics, physics-guided initialisation and transfer learning between bridges; keywords include "Time series forecasting"; whether it is a DeepONet / MIONet is not stated on the page | D8; D16 |
| Probabilistic neural operators for learning stochastic seismic response trajectories | Jungho Kim, T.H. Kim, Engineering Structures 2026, https://doi.org/10.1016/j.engstruct.2026.123077 | Whether DeepONet-based: not found. Its companion (Kim, Yi, Wang, Structural Safety 2025) was read in round three, found to be FNO-based and moved to the excluded section | D8; D14 |
| Conditional physics-informed deep operator networks for low earth orbit satellite trajectory prediction | Shuo Li et al.; Aerospace Science and Technology 2026; https://doi.org/10.1016/j.ast.2026.112153 | Title only | D8 |
| TransOKAN: Transformer operator Kolmogorov-Arnold network and its application to UAV dynamics modeling | Ruslan I. Abdulkadirov, Pavel A. Lyakhov, Nikolay N. Nagornov; Chaos, Solitons & Fractals 2026; https://doi.org/10.1016/j.chaos.2026.119040 | DeepOKAN lineage not confirmed | D8 |
| Uncertainty-quantified time-frequency neural operator (UQ-TF-NO) for discretization-invariant heart failure risk prediction from ECG signals | Victor Adeyi Odeh et al.; Applied Soft Computing 2026; https://doi.org/10.1016/j.asoc.2026.116388 | DeepONet lineage not confirmed | D8 |
| Physics-Constrained Deep Operator Network for Remaining Useful Life Prediction of Li-ion Batteries with Early-Cycle Data | Min-min Zhou et al.; SSRN preprint 2026 (not peer reviewed); https://doi.org/10.2139/ssrn.6992717 | Title only | D8, D9 |
| Physics-informed latent ensemble DeepONet with synthetic data for real-time thermal runaway prognosis of a lithium-ion battery | Jinho Jeong, Eunji Kwak, Junhyeong Kim, Ki-Yong Oh; eTransportation 2026; https://doi.org/10.1016/j.etran.2026.100575 | Journal version still title only; its PHM Society 2025 conference precursor was read in full in round three and is entry L14 | D8, D9; D10, D11 |
| A latent-coupled neural network for multiphysics long-term forecasting in reactor transients using sparse observations | Yu-Yan Xu et al.; Engineering Applications of Artificial Intelligence 2025; https://doi.org/10.1016/j.engappai.2025.112496 | Cites S-DeepONet and R2 | D8 |
| Chaotic time series prediction based on physics-informed neural operator | Qixin Wang et al.; Chaos, Solitons & Fractals 2024; https://doi.org/10.1016/j.chaos.2024.115326 | May be FNO-based PINO; not confirmed | D8 |
| Physics-informed deep operator learning for long-time simulation of nonlinear PDEs via temporal domain decomposition | S. Sarthak, Darbhashayanam Srinivasacharya; Engineering Applications of Artificial Intelligence 2026; https://doi.org/10.1016/j.engappai.2026.114261 | Descendant of T1 by citation | D8 |
| Sequential Deep Operator Neural Networks for Thermomechanical Modeling of Steel Solidification with Multi-inputs | Seid Koric, Qibang Liu, Diab Abueidda; Lecture Notes in Networks and Systems 2025; https://doi.org/10.1007/978-3-032-05159-2_35 | Cites S-DeepONet and MIONet; no abstract | D8 |
| Sequential Deep Operator Network for Time-Series Nuclear System Monitoring | Kazuma Kobayashi, Farid Ahmed, Samrendra Roy, Sajedul Karim Talukder, Syed Bahauddin Alam; NPIC&HMIT 2025; https://doi.org/10.13182/xyz-46588 | Title-only record | D9 |
| Other S-DeepONet / S-NOT / TNO citers with temporal titles | Kharazi, Edidem, Li, "A multiple-input neural operator surrogate for transient groundwater flow..." (SSRN 2026, https://doi.org/10.2139/ssrn.7642744; code record https://doi.org/10.5281/zenodo.23445185); Chang et al., "Physics-informed operator learning for electric motor thermal transients..." (SSRN 2026, https://doi.org/10.2139/ssrn.7202140); Luo, Zhao, Wang, "A temporal-mode-based lightweight framework for real-time full transient response prediction..." (Thin-Walled Structures 2026, https://doi.org/10.1016/j.tws.2026.115547); Yang et al., "Zero-Shot Physics-Consistent Imputation for Spatio-Temporal Sensor Databases" (LNCS 2026, https://doi.org/10.1007/978-3-032-39820-8_19) | Titles only | D8, D9 |

### Leads confirmed to exist but with unverified content

The following were seen only in search snippets, citing papers or bibliographic records. "Real-time flood forecasting using physics-informed deep operator network for solving the shallow water equations" (Xin Qi, Wuxia Bi, Yunfei Gu, Dawei Zhang, Wenqing Lin; Engineering Applications of Computational Fluid Mechanics 2026, https://doi.org/10.1080/19942060.2026.2685992): existence confirmed by D8, the snippet claim of stacked branches for inflow and rainfall series is unverified (D7, D8, D9); the gold open-access Taylor & Francis page returned 403 to D14, and D12 and D15 found a Zenodo code-and-data record for it (https://zenodo.org/records/18081767) that was not inspected. "Physics-informed operator learning for real-time battery state estimation" (Lorenzo Brancato, Alexander Gabriel Harej, Marco Giglio, Francesco Cadini; Applied Energy 2025, https://doi.org/10.1016/j.apenergy.2025.126987) and its PHM Society 2026 follow-up: metadata only; a search summary describes a MIONet-based temperature model on a real pack, unconfirmed (D4, D5, D8). "Deep learning operator network for plastic deformation with variable loads and material properties" (Koric, Viswanath, Abueidda, Sobh, Khan; Engineering with Computers 2023, https://doi.org/10.1007/s00366-023-01822-x) and "Novel DeepONet architecture to predict stresses in elastoplastic structures with variable complex geometries and loads" (He, Koric, Kushwaha, Park, Abueidda, Jasiuk; CMAME 2023, https://doi.org/10.1016/j.cma.2023.116277): records confirmed, content from search summaries only (D4, D8). The Hodgkin-Huxley paper (Centofanti, Ghiotto, Pavarino; CMAME 2024) and nested Fourier-DeepONet were resolved by full-text reads in round three and are now entries F22 and M15. flexDeepONet ("SVD perspectives for augmenting DeepONet flexibility and interpretability", Venturi and Casey, CMAME 2022, https://doi.org/10.1016/j.cma.2022.115718): citation-level only; Shift-DeepONet (Hadorn, ETH SAM report 2022): not found in OpenAlex (D6, D8). "Spectral modal operator learning framework with decoupled spatial and temporal representations for unsteady flows" (Won et al., Physics of Fluids 2026, https://doi.org/10.1063/5.0327449) and "Pretrain-finetune neural operator for multi-fidelity surrogate modeling of structural dynamic systems" (Li et al., Engineering Structures 2025, https://doi.org/10.1016/j.engstruct.2025.121218): records confirmed, details not found (D3, D8; re-tried by D14, still closed). "Scheduled Temporal Loss Weighting for Neural Operators" was read in full in round three, found to be FNO-only and moved to the excluded section. The stormwater "composite operator-based neural network" (Shatarah, Liu, Li; arXiv 2507.04682; Journal of Environmental Engineering 2026): whether it is a branch-trunk design is not verified (D6, D8). PI-HNO for transient magnetisation (Yachao Zhu et al., arXiv 2608.02965): abstract only, DeepONet link not found (D3). LaPON (arXiv 2505.12360): abstract only, branch-trunk status not found (D3).

Further leads with unread content (arXiv 2410.13762, the nuclear virtual-sensing DeepONet, was read in round three, found to have a single-scalar branch and no time history, and moved to the excluded section as out of scope): arXiv 2606.22946 (Neural Operator Processes, with a snippet-level "DeepONet-Attention" baseline; D2, D6); arXiv 2603.02261 (Attentive Stacked DeepONet / Quantum AS-DeepOnet), arXiv 2604.11972 (Multi-Head Residual-Gated DeepONet: low-rank gating, not attention, no history input), arXiv 2607.25790 (SpectONet), arXiv 2602.11626 (ArGEnT, transformer trunk for geometry), arXiv 2512.16074 (multi-operator DeepOSets), arXiv 2408.08005 (Inversion-DeepONet), arXiv 2506.06623 ("CNN-DeepONet" for classical DFT, spatial) (D2, D3); arXiv 2609.16066 and arXiv 2504.21243 (transformer neural operators, DeepONet relation unchecked; D2); "Physics-informed deep operator network for traffic state estimation" (arXiv 2508.12593), "A Physics-informed Deep Operator for Real-Time Freeway Traffic State Estimation" (arXiv 2508.08002), "Operator Learning for Power Systems Simulation" (arXiv 2510.09704), "Multiscale DeepONet for ... Building Seismic Wave Responses" (arXiv 2111.04860), two hemodynamics DeepONet records on PubMed (40039740, 41830841), "Bi-fidelity Modeling of Uncertain and Partially Unknown Systems using DeepONets" (arXiv 2204.00997), "Discovering and forecasting extreme events via active learning in neural operators" (arXiv 2204.02488), a NeurIPS 2023 workshop item "Physics-informed DeepONet for battery state prediction", a battery SOH/RUL paper at https://eudl.eu/doi/10.4108/ew.9524, EGU25-1863, a White Rose thesis on groundwater DeepONets, arXiv 2412.11967 and PMC10808608 (digital twins) (all D5, search snippet only); PI-KDeepONet (Koopman + DeepONet battery thermal field; ScienceDirect PII S1359431126030577; not found in OpenAlex), arXiv 2412.08009, arXiv 2609.11376, arXiv 2506.10973, MIGONet (arXiv 2611.05876), AP-MIONet (arXiv 2407.14921), FedDeepONet 2024 (arXiv 2410.13141), "DeepONet as a Multi-Operator Extrapolation Model" (arXiv 2411.07239; extrapolation across operators, not time), MD-NOMAD (arXiv 2404.15731), Conformalized Quantum DeepONet Ensembles (arXiv 2605.00330) (D6, D3); delay and fractional titles from D4 (arXiv 2412.08219, 2308.10501, 2509.26443, 2605.16594, 2510.08795); arXiv 2605.15754, 2608.11237, 2511.02962, 2507.10368 (D7); arXiv 2610.39041, 2602.09487, 2503.17941, 2608.13629, 2604.02124, 2311.14131, 2606.27982 and several journal titles listed at the end of D3; and "Hybrid DeepONet Architectures for Porous Media Flow Simulation" (CILAMCE 2025; D9). Three former leads in this list were resolved in round three and are now catalogue entries: MultiOKAN (L12), the IBPSA 2025 cooling-plant paper (M16) and the Research Square fractional-order paper (C18). Seeds for which no paper could be found at all: "TCN-DeepONet", "Attention-DeepONet", "Transformer-DeepONet", "Koopman-DeepONet", "DeepOHeat", "TimeSeries DeepONet", a WaveNet or dilated-convolution branch, a ViT branch over history frames, and DeepOKAN with sequence input. Round four changes three of these: a Vision-Transformer branch over past sensor frames exists in PIAN (A30), with a Transformer follow-up in ATT-DeepONet (A31); a Transformer-encoder branch on a time history exists in DeepOTransformer (R23); and DeepOHeat was seen by D19 as a re-implemented baseline or citation in two ICCAD 2024 papers (excluded section).

### Round-three leads (D10 to D15)

From D10 (existence confirmed by an API record unless noted; content unread). "Probabilistic latent dynamics network for efficient and scalable modeling" (Lu & Liu; Structural and Multidisciplinary Optimization 2025, https://doi.org/10.1007/s00158-025-04206-5) and "Decoder-free operator autoencoder for reduced-order modeling of dynamical systems" (Lu & Liu; Machine Learning for Computational Science and Engineering 2026, https://doi.org/10.1007/s44379-026-00087-7): both cite L-DeepONet; DeepONet basis and latent time-advance model unknown. "Exploring extrapolation of machine learning models for power system time domain simulation" (Arowolo, Stiasny, Cremer; https://doi.org/10.1016/j.segan.2025.101908): model not named in the abstract. "On the training of physics-informed neural operators for solving parametric partial differential equations" (CMAME 2026, https://doi.org/10.1016/j.cma.2026.119515): no abstract. Trans-Net (https://doi.org/10.1016/j.cpc.2024.109130), "Dual-level time-marching neural network" (https://doi.org/10.1007/s11071-025-11577-3), "SMS: Spiking marching scheme" (https://doi.org/10.1016/j.jcp.2024.113363), "Causality enforcing parametric heat transfer solvers for evolving geometries" (https://doi.org/10.1016/j.cma.2025.117764) and "Continuous spatio-temporal surrogate ... via Neural Differential Equations" (https://doi.org/10.1016/j.ijmecsci.2026.111952): all cite Wang & Perdikaris; whether any is a DeepONet is not found. Three citers without DOIs (a Koopman / neural-operator Hamiltonian PDE item, "Interpretable Functional Koopman Learning with Non-Markovian Closure", and a White Rose thesis "Learning the Evolution of Time-dependent Partial Differential Equations"): titles only. "A Shared Neural Gas-Exchange Model ... for Marine Diesel Engines" (https://doi.org/10.32604/fhmt.2026.094196): a recursive "Thermo Informed Neural Operator" calibrated against measured cylinder pressure; branch-trunk status not confirmed. "Frequency transfer and inverse design for metasurface ..." (Nature Communications 2025, https://doi.org/10.1038/s41467-025-57516-z): multi-fidelity DeepONet + "Euler latent dynamic network" extrapolating along frequency, not time. "Operator Learning for Delay Differential and PDE Systems through Structured Temporal Memory Kernels" (https://doi.org/10.1109/ichbc68357.2025.11414624) was read in full in round four (D18), found not to be DeepONet-based and moved to the excluded section. "Koopman operator for time-dependent reliability analysis" (https://doi.org/10.1016/j.probengmech.2022.103372): probably DeepONet as comparison only. PI-KDeepONet: still not found in arXiv, OpenAlex, Crossref or web search. Non-rollout DeepONet applications seen among DeepM&Mnet citers: a pre-trained DeepONet as a physics loss for plasma sheath parameters (https://doi.org/10.1063/5.0275149) and a DeepONet + U-Net fusion for 3D dynamic magnetic fields (https://doi.org/10.1109/tps.2026.3701725), which was read in full in round four (D18) and is now in the excluded section as DeepONet-based but out of scope. A Zenodo dataset record with rollout-evaluation code for DeepONet among other models ("Transient Hydrofoil Cavitation CFD Dataset", https://doi.org/10.5281/zenodo.23148647): simulated, no paper. Task-5 hits that feed no measured history: a battery benchmark where DeepONet "struggles with more dynamic loads" (arXiv 2508.08087), CoNBONet (arXiv 2603.21678) and a PI-DeepONet for UAV optimal control (arXiv 2611.27272). The NeurIPS ML4PS 2025 workshop version of Scheduled Temporal Loss Weighting was not read.

From D11 (unverified or unread). The eTransportation 2026 journal version of PILE-DeepONet (L14) and the MSSP 2026 PI-DADON paper (F25): no abstract. "Frequency-enhanced physics-informed virtual sensing ... of transmission towers under sparse measurements" (https://doi.org/10.1016/j.measurement.2026.124117) and "Physics-informed acoustic tribo-informatics operator learning ..." (https://doi.org/10.1016/j.jmapro.2026.10.009): matched the DeepONet query, no abstract. "Generative Surrogate AI for Real-Time Milling Dynamics ..." (ASME MSEC 2026, https://doi.org/10.1115/msec2026-182731): abstract says a DeepONet factorisation with time Fourier embeddings and FiLM conditioning maps machining conditions to force and vibration time series; synthetic data, no history input.  "Time-dependent reliability analysis of random vibration based on deep neural operator surrogate model" (search summary only; hosting page did not resolve). "Estimating Failure Probability with Neural Operator Hybrid Approach" (arXiv 2304.11894): time-history inputs not stated. Fractional-order titles: "An accelerated Alikhanov-DeepONet operator learning framework for time-fractional phase-field models" (https://doi.org/10.1016/j.cam.2026.117711), BINO (https://doi.org/10.1016/j.cam.2024.116191) and a "graph-informed ABC-FF DeepONet" thermal-runaway model (https://doi.org/10.1016/j.tca.2026.180391): records only; none takes a measured history. Battery records: FASTEST D3.3 deliverable (https://doi.org/10.5281/zenodo.20178598; abstract only) and "Degradation-Dynamics-Informed Learning for Future-Aware Battery Health Prognostics" (https://doi.org/10.2139/ssrn.5928714; DeepONet role not found). Still unread: Koric et al. 2023 plastic-deformation paper (no open copy; the arXiv id 2403.14795 returned under its title is a different paper), He et al. arXiv 2306.03645 (located, not read), the Brancato et al. battery paper (repository copy returns 403), "Sequential Deep Operator Network for Time-Series Nuclear System Monitoring" (not found by search), and the gas-turbine entry A2 (re-opened in round four by D16: still paywalled; authors, keywords and reference list now recorded in the entry).

From D12 (OpenReview review-only hits, theses and regional venues; unverified). ICLR 2027 Submission 41753 (https://openreview.net/forum?id=kfeBXUTVDu): a benchmark whose rebuttal table gives DeepONet an average score of 58.0 on a dataset called DYNASTY, below a last-value baseline (80.8), an LSTM (82.4) and reservoir computing (91.4); title unresolved. ICLR 2027 Submission 43205 (https://openreview.net/forum?id=r5qNxazQE5; method "SONAR"): baseline table lists S-DeepONet with a "native recurrent branch with sensor history and coordinate trunk". ICLR 2025 Submission 11340 (https://openreview.net/forum?id=TyycdsNeeg; "Zebra"): a DeepONet baseline conditioned on two frames "struggles more to model 2D-dynamics". ICLR 2026 Submission 13902 (https://openreview.net/forum?id=SA5XBWOoZr; "Energy-Constrained Operator"): a dissipativity projection layer compared only with an "unconstrained DeepONet", which a reviewer notes fails immediately. ICLR 2027 Submission 16408 (https://openreview.net/forum?id=b4XiwQn65S): a rebuttal table ranks DeepONet alongside PatchTST, TimeMachine, ConvLSTM and Earthformer (topic unresolved). EGU25-15171 (PI-DeepONet for 2D shallow water, DOI 10.5194/egusphere-egu25-15171): abstract read; not a history-input design. Zenodo record 18081767 (code and data for the PI-DeepONet flood-forecasting lead of Qi et al.): not inspected. Zenodo "VMD-ResDeepONets / VMD-DeepONets" by Biao Chen (https://zenodo.org/records/12532266): not inspected. "State Control of Stochastic Lorenz63 Model Based on Next-State Prediction with DeepONet" (Sudo, Nambu, Hosoe, Hagiwara; SCI'26, DOI 10.11509/sci.SCI26.0_376): metadata only. "Comparative study on the applicability of time-series models to bridge monitoring data" (Takeya, Miyamoto; JSCE AI and Data Science 2026, DOI 10.11532/jsceiii.7.3_1218): real GNSS bridge data, FNO has the lowest error; whether a DeepONet is included is not stated. Thesis leads matching "deeponet" but not read: MIT DSpace (Gupta 2022, https://hdl.handle.net/1721.1/147444; Guth 2023, https://hdl.handle.net/1721.1/152670; Lütjens 2023, https://hdl.handle.net/1721.1/151644; Chen 2026, https://dspace.mit.edu/handle/1721.1/169983; Williams 2026, https://dspace.mit.edu/handle/1721.1/176353), HAL (https://theses.hal.science/tel-05737419v1, tel-04232758v1, tel-04697410v1, tel-04607497v1, tel-04689996v1, tel-04336969v1, tel-05398968v1, tel-05759390v1), and a TUM master's thesis on acoustic wave equations (https://mediatum.ub.tum.de/doc/1728109/1728109.pdf). The papers behind FastDON (A29) and traffic-surrogate-rl (R21) were not found.

From D13 (titles or metadata only; OpenAlex reports a DeepONet mention in the body, role unknown). A Seoul National University thesis on DeepONet-based optimal control of a large factory refrigeration system (2025; title only; possibly related to M16). "Graph-Structured Operator Learning with Conformal Calibration for Airport Network Forecasting" (CEUR 2026); "Fractional-Order Neural Operators for Modeling Nonlocal Dynamics in Ecosystem and Air Quality Prediction" (DOI 10.1007/978-3-032-19303-2_31); "Operator-Based Machine Learning Framework for ... Stormwater Infrastructure" (DOI 10.1061/joeedu.eeeng-8600; probably the journal version of the stormwater lead above); "Time-series forecasting and refinement within a multimodal PDE foundation model" (DOI 10.1615/jmachlearnmodelcomput.2025057618); "A Deep Operator Network for Online Traffic Flow Estimation ..." (TU/e portal 2024; probably the thesis version of V11); "Learning Epidemic Trajectories Through Kernel Operator Learning" (not DeepONet per abstract); "Continuous Domain Generalization" (NeurIPS 2025); "A physics-informed machine learning framework for climate-aware digital twins in decentralised energy systems" (Applied Energy 2026); "Exploring nontraditional LSTM architectures for modeling demethanizer column operations" (2024); DSPR (arXiv 2604.07393); "Site-Specific Post-Processing of Spectral Wave Forecast by Learning From Buoy Measurements" (DOI 10.1029/2026jh001454); "Physics-Guided Memory Network for building energy modeling" (arXiv 2508.09161); BasisFormer (arXiv 2310.20496; not checked for a DeepONet link). The STFO appendix that would state the DeepONet baseline configuration (F37) and the per-encoder tables of Continuous Horizon Forecasting (F36) were not read in round three; both were read in round four by D17 (the appendix turned out to contain no DeepONet configuration).

From D15 (unverified non-arXiv leads from a partial OpenAlex pull; titles and DOIs as returned; none read). "A Branch-Attention DeepONet for Brake Cylinder Pressure Prediction in a Railway Brake Operating Unit" (DOI 10.7782/jksr.2026.29.5.463); "Prediction of gas production for shale matrix-fracture systems using deep operator network-ensembled physics-informed ne..." (DOI 10.1016/j.engeos.2026.100629); "Prediction of transient heat exchange performance of energy pile groups using a physics-constrained DeepONet" (DOI 10.1016/j.renene.2026.126644); "PRT-DeepONet with sequentially coupled velocity and concentration prediction for pore-scale reactive transport" (DOI 10.1016/j.advwatres.2026.105576); "Fourier-based DeepONet for Time-Lapse Seismic Inversion" (DOI 10.3997/2214-4609.202639028); "Decoupling thermo-mechanical signals in ionic hydrogels via deep operator networks" (DOI 10.1063/5.0324631). Also unread: the review arXiv 2605.21903 (mentions DeepONet in its abstract; HTML 404) and arXiv 2512.01421. About 225 further 2025-2026 "deeponet" arXiv records were screened by title or abstract and judged not sequence-relevant (examples: 2606.28519, 2606.20015, 2610.41532, 2607.28762, 2611.07059).

### Round-four leads (D16 to D19)

From D19 (shortlisted in the systematic IEEE Xplore full-text search but unread; identified by Xplore document number, the page being ieeexplore.ieee.org/document/ followed by the number). For all of them, whether the model is DeepONet-based and whether it takes a history input is not found. **Two are marked by the notes as worth a retry** once Xplore access resumes: 11643304, "Spatiotemporal Modeling and Prediction for Battery Temperature Field Under Sparse Sensing Guided by Physical Priors" (IEEE TTE, Early Access, no HTML body; the truncated abstract describes a "data-driven spatiotemporal modeling framework guided by physical priors (STM-Pro)" for out-of-sample temperature-field prediction; its full text matched LSTM, GRU, recurrent, time series, forecasting, prediction horizon and autoregressive; the notes call it the most promising unread item), and 11622815, "Mechanism-data hybrid driven forecasting of ship maneuvering motion" (matched the "deep operator networks" wording; no HTML body). Ten more have no HTML body (Early Access or PDF-only; only a truncated search-record abstract was seen): 11794960, "Physics-Informed Backward Kolmogorov Neural Operator for Few-Shot Remaining Useful Life Prediction" (IEEE Transactions on Reliability; matched LSTM, sliding window, history); 11803050, "STONet: A Neural-Operator-Based Spatio-Temporal Forecasting Network for Weather Prediction" (a name shared with F45; whether it is the same work was not established); 11305111, "Real-time digital twin inference for melt pool dynamics using deep neural operators"; 11793184 (three-axle vehicle hybrid dynamics, load-gated GRU); 11622622 (Sig-FiLMNet, battery SOH); 11534857 (pouch-cell temperature distribution); 11552803 (hysteresis model for compliant actuators); 11635973 (hypermodulated neural operator, data-centre thermal); 11812808 (PMSM digital twin / virtual sensing); 11674234 (servo-motor dynamic reliability). Seven were refused when Xplore paused access: 10913800, "A Novel LSTM and Graph Neural Networks Approach for Cardiovascular Simulations"; 11268096 (thermal runaway prediction and fault diagnosis); 11350940, "EDFA Operator"; 11592735 (internal temperature field construction with a physics-guided network, battery); 11643720 (low-load fault detection); 11742409 (TERRA-DT); 11745023 (R3T-Net, 3D temperature field reconstruction). Also not opened: 11613540, 11541222 and 11684489 (no HTML body), and four operator-learning titles returned by the branch/trunk queries that exclude the DeepONet wording, none with a history-input title: "Thermal Optimization with Low-Rank Tensor Representation of Operator Learning Models" (11052462), "Advanced Spatial Temperature Monitoring of Power Modules via Fourier Neural Operator-Based Thermal Model" (11168963), "Research on Intelligent Prediction Method of Underwater Acoustic Field Based on Parabolic Equation" (10868249) and "Parameter-Efficient Neural Differential Equation Solvers via the Horner Scheme" (11719527).

Borderline, recorded but not counted as a catalogue entry (D19). "Reinforcement Learning-Enhanced Model-Free Adaptive Predictive Control With Residual-Neural Compensation for Heavy-Duty Gas Turbine Generation Systems" (Ren Liu, Congzhi Huang, Haofei Wang, Shuzhi Sam Ge; IEEE Transactions on Systems, Man, and Cybernetics: Systems, 2026; peer reviewed; https://doi.org/10.1109/TSMC.2026.3714559; https://ieeexplore.ieee.org/document/11626560). Access: full text, partial (the DeepONet subsection and data sentences were read; Table II not read); code not found. A vanilla DeepONet (branch on "sampled input functions", trunk on "sampling locations") is trained on input-output trajectories of the turbine and "used only for repeatable validation and PPO training"; the deployed controller is model-free with an LSTM residual compensator. To choose the simulator the authors compared ANFIS, MLP, CNN, LSTM, KAN, DeepONet and a Transformer under the same split: "Transformer gives the smallest power error, whereas DeepONet gives the best temperature prediction and remains close in the power channel." Inputs and outputs of the DeepONet: how it is fed (full input trajectory or a lag window) is not stated in the sentences read; the "input-lag length" in the paper refers to the LSTM compensator. Data: 1-s sampling, "1000 samples reserved for validation-model testing", described as "data-calibrated"; the origin of the data was not established from the text read. Useful only as one more DeepONet-versus-LSTM/Transformer comparison on plant-type data, with its numbers in an unread image table.

From D16, D17 and D18 (still unread or unverified). LED-Net (R17) and the WECC composite-load PI-DeepONet are Early Access on IEEE Xplore with no HTML body; LED-Net is the most relevant unread IEEE entry and should get an HTML version once it is assigned to an issue. Google Scholar lists 198 citing works for S-DeepONet (Web of Science count 117), but the citing list returned a CAPTCHA page, so no citing titles were obtained; a "cited by" sweep done by hand could still surface titles the catalogue lacks ([Google Scholar](https://scholar.google.com/scholar?q=%22Sequential+Deep+Operator+Networks+%28S-DeepONet%29+for+predicting+full-field+solutions+under+time-dependent+loads%22)). A review returned by Europe PMC for the WeatherBench / ERA5 query, "AI for science: Progress, challenges, and perspectives" (Innovation 2026), could not be checked because the full-text endpoint returned HTTP 500 (D17). The open-access papers that stayed behind publisher bot checks are listed in the search-limits section below.

## Papers checked and excluded as not DeepONet-based

These were opened or screened and judged outside the branch-trunk family, or (where a row says so) DeepONet-based but outside the scope of history inputs; they are listed so they are not mistaken for in-scope DeepONet variants. Several are useful background for sequence handling. Rows from "Scheduled Temporal Loss Weighting" onward were added in round three (D10 to D15); three of them (Scheduled Temporal Loss Weighting, PI-SONet, and the Kim, Yi and Wang Structural Safety paper) were moved here from the leads or the catalogue after full-text reads, and the nuclear virtual-sensing lead arXiv 2410.13762 was moved here as out of scope. Rows from the Volterra memory-kernel operator onward were added in round four (D16 to D19): two former leads were read in full on IEEE Xplore and found not to be DeepONet-based (the Volterra memory-kernel operator and the hydraulic-transient "multi-step neural operator"), and one former lead was found to be DeepONet-based but out of scope (the DeepONet + U-Net magnetic-field surrogate).

| Paper | Why excluded | Direction |
|---|---|---|
| State-space models are accurate and efficient neural operators for dynamical systems (Hu, Daryakenari, Shen, Kawaguchi, Karniadakis; arXiv 2409.03231; Neural Networks 2025 per D8) | Mamba is a standalone sequence-to-sequence operator; DeepONet, GRU and LSTM are among 11 baselines, which Mamba beats (e.g. long-time pendulum about 0.035 versus 0.86 relative error). Full text + code read. Its "real-world" PK-PD case appears to be generated data | D1, D2, D3, D4, D7 |
| Mamba Neural Operator (arXiv 2410.02113); Latent Mamba Operator (arXiv 2505.19105) | State-space operators, not branch-trunk (snippet level) | D1 |
| Transformers as Neural Operators for Solutions of Differential Equations with Finite Regularity (Shih, Peyvan, Zhang, Karniadakis; arXiv 2405.19166) | Encoder-decoder transformer; describes cross-attention as analogous to branch-trunk; vanilla DeepONet "did not work" on Izhikevich | D2 |
| ASNO: An Attention-based Spatio-Temporal Neural Operator for Evolving Physics (arXiv 2506.11328) | Transformer encoder over 5 past states with positional encodings + nonlocal attention operator; DeepONet is a baseline | D2 |
| ICON (arXiv 2304.07993, PNAS); Graph ICON (arXiv 2603.12725); UNICON (arXiv 2607.28432); ICON for optimal execution (arXiv 2501.15106) | In-context operator transformers; not branch-trunk | D2, D9 |
| DiTTO (arXiv 2307.09072); ViTO (arXiv 2303.08891); PINTO (arXiv 2412.09009) | U-Net/transformer operators; relation to DeepONet not stated | D2 |
| HAMNO (arXiv 2606.11963) | Abstract does not mention DeepONet | D2, D3, D7 |
| Enhanced accuracy through ensembling of randomly initialized auto-regressive models (arXiv 2507.03863) | Members are DiTTO U-Nets | D3 |
| Long-time Integration of Nonlinear Wave Equations with Neural Operators (arXiv 2410.15617) | FNO main model; DeepONet a weaker baseline | D3 |
| Recurrent Neural Operators (arXiv 2505.20721), HERO, LGNO, MPNO, PCM-NO, LSR-Net, FI-Conv, Neural Dynamical Operator (arXiv 2311.11798), A Neural Operator based on DMD (arXiv 2507.01117), LEON, "Rethinking materials simulations" (arXiv 2312.05410), TANTE (arXiv 2502.08574), AeTHERON | Rollout-training ideas of interest but no branch-trunk DeepONet per abstracts | D3, D7, D8 |
| Autoregression-Free Neural Operators (arXiv 2605.25413); History-Aware Neural Operator (arXiv 2506.10352); Recurrent neural operator (arXiv 2210.17443); Memory Neural Operator; Laplace neural operator (arXiv 2303.10528); HS-FNO (arXiv 2605.09523) | FNO-based or not positioned as DeepONet variants | D4, D7 |
| Learning the Constitutive Behavior of Materials via Neural Operators and Causal Attention (arXiv 2609.02194); Fractional Laplace Neural Operators (arXiv 2610.00515) | DeepONet not mentioned on the abstract page | D4 |
| Kinetic-Mamba (arXiv 2512.14471); A Unified Mamba-MoE Surrogate ... of Inverter Transients (arXiv 2608.15051); Dynamic State Estimation from Sparse PMUs via Physics-Informed Graph Neural Operators (arXiv 2611.10468) | Mamba or graph operators without DeepONet structure; notable because the DeepONet-Grid-UQ group has moved to Mamba for measurement-window forecasting | D8 |
| TANO (CMAME 2026, https://doi.org/10.1016/j.cma.2026.119374); Sliding physical invariant neural operator (National Science Review 2026); Mechanics-audited stateful operators (EAAI 2026) | DeepONet lineage not stated | D8 |
| HC-Monet (ICASSP 2026); Operator-learning-inspired Modeling of Neural ODEs (BFNO, arXiv 2312.10274); ZNO (arXiv 2605.02356) | "Operator network" in name only, or FNO-derived; DeepONet only cited | D9 |
| Sea-surface-temperature transformer (IEEE GRSL 2025); Sensor-informed structural nowcasting (Applied Mathematical Modelling 2026) | No DeepONet, or present-time reconstruction only. The hydraulic-transient "multi-step neural operator" (IEEE MEAI 2026) that stood in this row as "lineage unverified" was read in full in round four and has its own row below | D9 |
| Option-pricing and calibration operator papers (e.g. arXiv 2511.06451) | Finance, but pricing surrogates rather than time-series forecasting | D9 |
| DeepONet-based but out of scope for history inputs: Operator learning for predicting bulk wave parameters of spectral wave models (arXiv 2604.06433); Learning bias corrections for climate models using deep neural operators (arXiv 2302.03173); DeepONet-Based Learning of Time-Varying Observer Gains (Preprints.org 2026); BiONet-TSE (Systems 2026); Fast Probabilistic Power Flow via DeepONet-GPR | Surrogate, estimation or static uses; no sequence-input forecasting | D9 |
| SPINONet (arXiv 2603.21674); Quantum DeepONet (Quantum 2025) | No temporal-input mechanism (snippet only) | D7 |
| Scheduled Temporal Loss Weighting for Neural Operators (Coker, Wang, Khan, Jimack; ICCS 2026, LNCS, https://doi.org/10.1007/978-3-032-29924-6_15; camera-ready PDF read in full) | Moved here from the leads in round three. FNO only: no DeepONet, branch or trunk anywhere in the paper. It is the clearest controlled comparison of teacher forcing, input noise, horizon curricula and scheduled-sampling-style curricula (its loss-weight schedule lowers nRMSE by 62.5% on viscous Burgers and 40.3% on KdV; curricula moving toward teacher forcing hurt), and none of it has been repeated on a DeepONet | D3, D8 (lead); D10 |
| PI-SONet (Varghese, Liu, Chen, Zhu, Darbon, Karniadakis; arXiv 2605.14332; full text + code https://github.com/alanjohnvarghese/physics-informed-sonet) | Formerly entry L6. Latent Hamiltonian solver + conditional symplectic decoder; no branch-trunk split; DeepONet only cited; no history mechanism | D3; D14 |
| A composition of simplified physics-based model with neural operator for trajectory-level seismic response predictions (Kim, Yi, Wang; Structural Safety 2025; arXiv 2506.10569 read) | Formerly a title-only lead. FNO-based (C-PhysFNO); no branch or trunk. The companion Engineering Structures 2026 paper stays unread | D8; D14 |
| Latent Twins (arXiv 2509.20615; Machine Learning: Science and Technology 2026) | Autoencoder pair + latent map; DeepONet only a baseline (relative error 6.2e-1 versus about 2.3e-2 on shallow water). Its real-data NCEP/NCAR experiment does not involve a DeepONet | D10 |
| DLDMF (arXiv 2603.12676); autoencoder + latent neural ODE (arXiv 2502.08683); SMORE (arXiv 2609.33205); "Learning to evolve by matching velocities" (arXiv 2611.00448); VAMO (arXiv 2609.16621) | Latent-dynamics models; DeepONet absent or only in related work | D10 |
| PI-DOSnet (arXiv 2606.22514; JCP); "Using Neural Implicit Flow to represent latent dynamics" (arXiv 2404.17535); Spatiotemporal Graph Operator Network (SSRN, DOI 10.2139/ssrn.6379153) | Operator-splitting blocks, NIF comparison, or explicitly contrasted with DeepONet | D10 |
| Generalized Koopman Neural Operator (IEEE TTE 2025); Koopman Theory Assisted FNO (ICMERR 2026); SINDy-SHRED (arXiv 2501.13329); Adversarial Autoencoders in Operator Learning (arXiv 2412.07811) | Koopman / SINDy hits without a DeepONet inside; no DeepONet + SINDy or DeepONet + Koopman lifting was found | D10 |
| UNOP (IJCAI 2026); Neural Manifold Operators (KDD 2024); PIPNO (arXiv 2502.19543); "Data-assisted, physics-informed propagators for recurrent flows" | Citers of Wang & Perdikaris that are not DeepONets | D10 |
| arXiv 2510.17887; arXiv 2509.00867 | "Curriculum" / "pushforward" used in a non-temporal sense | D10 |
| Virtual Sensing-Enabled Digital Twin Framework for Real-Time Monitoring of Nuclear Systems Leveraging Deep Neural Operators (Hossain, Ahmed, Kobayashi, Koric, Abueidda, Alam; arXiv 2410.13762; npj Materials Degradation 2025) | Formerly a lead (branch type unchecked). DeepONet-based but out of scope: the branch receives a single scalar (average inlet velocity), the trunk 11,340 coordinates; 5,000 steady CFD simulations; no sequence model, no time history, no measured data. Related: "Deep neural operator-driven real-time inference ... for nuclear energy systems" (Scientific Reports 2024), abstract only, no measured stream | D1, D7 (lead); D11 |
| Krstic-school delay-compensated backstepping papers (abstract only): Wang, Diagne, Krstic, IFAC-PapersOnLine, https://doi.org/10.1016/j.ifacol.2025.01.070; Zhang, Qi, https://doi.org/10.1016/j.ifacol.2025.08.082; Hu, Qi, Zhang (arXiv 2501.18201), https://doi.org/10.1016/j.ifacol.2025.08.085; Jiang, Wang, https://doi.org/10.1109/ascc70886.2026.11702274 and https://doi.org/10.1002/rnc.70714 | DeepONet-based, but the delay is absorbed analytically as a transport PDE and the network maps plant coefficient functions to gain kernels: no history input (same class as C14). Round four (D18) read the Jiang & Wang ASCC paper in full on IEEE Xplore ("Neural Operator for State Feedback Regulation of Parabolic PDE with Time Delay", Yu-Chen Jiang, Jun-Min Wang; 2026 15th Asian Control Conference, 17-21 June 2026; peer reviewed; https://ieeexplore.ieee.org/document/11702274; code not found) and confirmed the reason: two DeepONets take plant coefficient functions (and the boundary trace of the first kernel) on the branch side and kernel coordinates (x, y) on the trunk side and output backstepping kernels; the delayed input history enters the control law analytically through a transport-PDE state, not through the network; simulated (8,000 coefficient / kernel pairs), no baselines, layer types and sizes not found | D11; D18 |
| Sampling-Horizon Neural Operator Predictors for Nonlinear Control under Delayed Inputs (arXiv 2603.29119) | FNO only; DeepONet only in related work | D11 |
| Neuro-Symbolic Operator for ... Piezoelectric Systems (arXiv 2505.24578) | FNO + sparse regression; DeepONet a weak baseline out of distribution | D11 |
| Learning nonlinear integral operators via RNNs (arXiv 2310.09434); MINPO (arXiv 2512.17273); FNOs for Non-Markovian Processes (arXiv 2507.17887); D-SENO (arXiv 2601.17407); RaNN-DeepONet (arXiv 2503.00317) | No DeepONet, or (RaNN-DeepONet) a random-feature PDE method, not a recurrent reservoir on a time history (search-summary level) | D11 |
| Static or parametric power-system DeepONet surrogates: WECC composite load model PI-DeepONet (https://doi.org/10.1109/tii.2026.3741543); DC-arc black-box models (https://doi.org/10.1063/5.0297452); EGU26-11641 (Adaptive FNO for renewables) | No measured history input, or not a DeepONet. Round four (D18): the WECC paper (Ruizhe Xu, Yu Wang; IEEE Transactions on Industrial Informatics, Early Access, 23 Oct 2026; https://ieeexplore.ieee.org/document/11746923) is still abstract only because it has no HTML body; its abstract describes a "parameterized physics-informed deep operator network (PPI-DeepONets)" that learns "the explicit mapping from parameters to system responses", consistent with the exclusion | D11; D18 |
| Operator-learning forecasters on OpenReview: UFO (https://openreview.net/forum?id=Rfd16XznFg); Khatri-Rao Neural Operators (ICML 2025 poster); StaLiNO; SHIFT; DTNO (all ICLR 2027, withdrawn); Sonnet (AAAI 2026); GAFNO (ICDM 2023); SKOLR (ICML 2025); Single-Step Operator Learning for Conditioned Time-Series Diffusion Models (NeurIPS 2025; uses ETT, Traffic, Electricity, Weather, Solar) | FNO-, Koopman- or frequency-operator-based; none mentions DeepONet or a branch-trunk structure. These are the operator-learning papers that do use ETT-type benchmarks | D12 |
| Sirota et al. 2025, TFNO-opt for transient reservoir flow (Vestnik SPbU, DOI 10.21638/spbu10.2025.306); "Hybrid Quantum Deep Operational Echo State Operator" (APS abstract) | FNO variants with DeepONet only cited; not a DeepONet per a search summary | D12 |
| KRNO, "Shifting Time: Time-series Forecasting with Khatri-Rao Neural Operators" (ICML 2025; full text + code); SKNO (arXiv 2505.11766) | Kernel-integral or spectral operators. DeepONet is a baseline only in their simulated-PDE tables (last of four on every SKNO benchmark, e.g. 1D Burgers 8.99e-2 versus 5.5e-4) and is absent from their real-data tables (MIMIC, M4, crypto; ERA5 wind) | D12, D13 |
| DETNO (arXiv 2508.19389); ATPO (arXiv 2611.01270) | Transformer / FNO-based traffic operators; DETNO uses the ON-Traffic DeepONet (V11) as a baseline; ATPO merely cites DeepONet | D13 |
| PDETime (arXiv 2402.16913); NeuTSFlow (arXiv 2507.09888) | "Neural operator" forecasters on ETT, Electricity, Traffic and Weather; INR / latent-solver or FNO-like spectral designs that cite DeepONet only as background; no branch-trunk split, no DeepONet baseline | D13 |
| DeepTime (ICML 2023, arXiv 2207.06046); TimeFlow (TMLR 2024, arXiv 2306.05880); "Learning Differential Operators for Interpretable Time Series Modeling" (arXiv 2209.01491); SiGMA (arXiv 2605.31129); "Temporal Operator Attention" (arXiv 2605.11287); SST estimation from sparse streaming observations (arXiv 2601.21913) | Structurally close time-index or "operator" models that do not mention DeepONet in the text read | D13 |
| NeurOCNN (ICML 2026, https://icml.cc/virtual/2026/poster/62493); GICON (arXiv 2603.12725, already listed above as Graph ICON) | Not branch-trunk. NeurOCNN classifies real physiological signals with spline-kernel convolutions; GICON forecasts real air-quality station data in context and mentions DeepONet in one related-work sentence | D13 |
| Citation-only body mentions in "empty" domains: GloFAS runoff-field forecasting (PLOS ONE 2026); shale-gas production forecasting (Processes 2026); "Improving regional weather forecasts with neural interpolation" (arXiv 2505.12040); load-forecasting papers (DOI 10.1186/s42162-025-00481-0; arXiv 2507.08906); weather design-space study (arXiv 2410.07472); Generalized Spherical Neural Operators (arXiv 2512.10723); transportation foundation-model baselines (arXiv 2602.24238); arXiv 2611.31479 | DeepONet appears only in related work or the bibliography; none evaluates one | D13 |
| "Do Better Scores Mean Better Physics?" (arXiv 2610.00415); Chain of Operators / ICON harness (arXiv 2606.12318); patient-specific biomarker dynamics (arXiv 2507.16148) | Real-data temporal operator papers (PIV frames; air quality; ADNI) that use FNO / CNO / Transolver, ICON or eigenfunction operators; no DeepONet | D15 |
| Hybrid twinning with PBDW and DeepONet (arXiv 2512.11834); "A Critical Assessment of PINNs and Operator Learning for Geotechnical Engineering" (arXiv 2512.24365; code https://github.com/geoelements/ml-geo) | DeepONet-based but static, no time dimension. The second reports a negative cost result: the DeepONet is about 50x slower per query than a finite-difference solver | D15 |
| Operator Learning for Delay Differential and PDE Systems through Structured Temporal Memory Kernels (DNOV; Dongni Jia, Shuai Li, Haibo Shi, Xiaofeng Zhou; ICHBC 2025, IEEE, peer reviewed; https://ieeexplore.ieee.org/document/11414624; full text read, Tables I-III read from images; code not found) | Moved here from the leads in round four. **Not DeepONet-based**: the word DeepONet does not occur in the body text, and the spatial encoder "may be instantiated as a Fourier Neural Operator, a Koopman Neural Operator, or another operator-learning architecture". It is a history-input model of an adjacent kind: a one-step stepper whose memory part sums a learned, lag-indexed kernel over K+1 encoded past states (a discrete Volterra / causal temporal convolution), with group-lasso and smoothness penalties so that the kernel's peak identifies the delay (recovered 0.118 versus true 0.12). Simulated only (a delayed FitzHugh-Nagumo ODE and a reactor with a transport delay). One-step MSE on the two problems (read from images): Window-MLP 1.8e-3 / 2.6e-3; LSTM 1.2e-3 / 1.7e-3; GRU 1.1e-3 / 1.6e-3; Markovian FNO 9.5e-4 / 1.2e-3; DNOV 3.8e-4 / 5.6e-4. No DeepONet baseline; which encoder was used and the baselines' window lengths are not found. Comparable in purpose to C17's learned time shift in the trunk | D10 (lead); D18 |
| Physics-Informed Multi-Step Neural Operator for Hydraulic Transient Prediction in Liquid-Fuel Pipelines (Yinwei Luo, Haochong Li, Xiang Zhou, Jiyu Liu, Delun Ye, Qingzhao Liu, Qi Liao; MEAI 2026, IEEE, peer reviewed; https://ieeexplore.ieee.org/document/11795264; DOI 10.1109/MEAI71957.2026.11795264; full text read, Table III read from an image; code not found) | Formerly a title-only item marked "lineage unverified". **Not a DeepONet, and barely a history-input model**: despite the name (the notes abbreviate it PMNO; it is unrelated to catalogue entry T20), the model is a single fully connected network on (x, t, end-point flowrate, mean historical flowrate) with two linear heads, trained with water-hammer residuals in three stages. There is no branch/trunk split, the word DeepONet does not appear, and the 30-step history is reduced to one scalar, its mean. Simulated (a commercial pipeline simulator; 80 cases per scenario, 16 test cases, one seed). Its large margins over MLP, LSTM, BiLSTM-attention and TCN baselines are not evidence about architecture: the MLP with the identical architecture scores R2 below 0 on everything, no ablation separates the training schedule from the physics loss, and the head errors are probably in normalised units (not stated) | D9 (row); D18 |
| Residual Fusion of DeepONet and U-Net for 3-D Dynamic Magnetic Field Prediction in Vacuum Circuit Breakers (R-Deep-UNet; Jingjie Yang, Xiaoming Liu, Hai Chen; IEEE Transactions on Plasma Science, vol. 54, issue 10, October 2026, pp. 4799-4807, peer reviewed; https://ieeexplore.ieee.org/document/11568922; full text read, tables not read; code not found) | Formerly a lead. DeepONet-based in part (a DeepONet conditioned on the instantaneous current and contact gap corrects a U-Net through a residual fusion module) but out of scope for history inputs: each time instant is predicted independently from that instant's current and displacement, with no lookback window and no sequence model. Simulated finite-element fields (1,000 samples); R2 0.9995 in the text | D10 (lead); D18 |
| IEEE Xplore papers screened by D19 in which a DeepONet takes a full input function or parameters (Xplore document numbers): Graphical-DeepONet contingency screening (IEEE TII 2026, 11214458; explicitly "without waiting for initial trajectory"); analog-circuit DeepONet (ONCON 2023, 10430836; excitation over the whole interval in the branch, LSTM only as comparison); nonlinear dynamic system DeepONet with a CNN (CAC 2021, 9728625); interdependent systems recovery (RWS 2022, 9984029); aortic pressure waveform (EMBC 2024, 10781510); baculovirus-insect cell PI-DeepONet (ICC 2024, 10883680); Mars-entry bank-angle profiles (CAC 2024, 10864930); tuberculosis ODE solvers (NILES 2025, 11232024); metallized film capacitor temperature field (COMPEL 2026, 11798318); particle-based communications (IEEE T-NB 2026, 11520472; DeepONet as comparison); PI-MIONet one-step state transition for battery modules (2026, 11682322); WDM waveform simulation (JLT 2023, 10195160); Layer-Interaction DeepONet for optical fibres (JLT 2025, 11122885; modified branch-trunk coupling with layer-wise products, LSTM a baseline only) | DeepONet-based but out of scope for history inputs: no history window found when the body text was screened for sentences mentioning DeepONet, branch, trunk or history | D19 |
| IEEE Xplore papers screened by D19 that are not DeepONets or only cite one (Xplore document numbers): FNO surrogate for power-electronic converters (ICRERA 2026, 11801074; full body read; FNO NRMSE 1.72% / 2.08% against 3.12% / 3.67% for LSTM, from text); car-following model tuning (WECONF 2026, 11553441; DeepONet is one of several regressors, its inputs are not described, and the authors flag their LSTM result as anomalous); a "Deep-Onet" classifier for Olympic-medal prediction (2025, 11141932; no architecture given); conservative-dissipative structure-preserving operator (2026, 11632808); mass-conserving autoregressive FNO for battery diffusion (2026, 11695516); time/space-separation survey (IEEE T-ASE 2026, 11543325); ARO and FaStTherm (ICCAD 2024, 11126198 and 11126239; DeepOHeat only as a re-implemented baseline or citation); MLGCWNet (IEEE T-VT 2026, 11614474) and knowledge-informed learning for induction furnaces (2026, 11643833), with DeepONet only as a comparison model; Mamba sequence modelling for MPC (2026, 11657796); eighteen further papers that mention DeepONet one to three times as related work (11216363, 11260354, 11385642, 11443261, 11495199, 11585030, 11631820, 11738157, 11084809, 11107997, 10590244, 10638111, 10992916, 11312671, 11313185, 11604138, 11704299, 11760952); three with no DeepONet mention in the body (10464365, 11259933, 11609597) | Not branch-trunk, or DeepONet only cited or used as a comparison model | D19 |
| Europe PMC and web hits screened by D17: Cauchyformer (ACS Omega 2026, doi 10.1021/acsomega.6c02954); "Reduced order modeling with shallow recurrent decoder networks" (Nature Communications 2025); "Transformer based models with hierarchical graph representations for enhanced climate forecasting" (Scientific Reports 2025); "Learning turbulent flows with generative models for super resolution and sparse flow reconstruction" (Nature Communications 2026); "Quantum-informed machine learning for predicting spatiotemporal chaos" (Science Advances 2026); DeltaTSF (arXiv 2611.16514) | The first two run a DeepONet, but not on a forecasting benchmark: Cauchyformer trains it as a baseline beside Informer, Reformer, DLinear, RLinear, Crossformer, PatchTST and iTransformer for spectrum inference of photonic metasurfaces, and the second uses POD-DeepONet as a reduced-order-modelling baseline on simulated flows. The next three cite DeepONet in one sentence. DeltaTSF's abstract page has no mention of DeepONet, neural operators or branch / trunk | D17 |

## Flagged low-credibility records (DOI prefixes 10.64972 and 10.68406)

Round three saw the same cluster again and added records. D11 found "Random-Feature DeepONet-FNO Surrogate for Bus Bunching Recovery under Variable Boarding Demand" (Journal of Data-Centric Engineering Science 2026, https://doi.org/10.68406/jdces.2026.vol4iss3na9:123-138) and re-encountered the DeepONet-Kalman compressor record. D13 saw the DeepONet-GRU alarm-flood record again and identified the two duplicated "Koopman Neural Operator Model for Wake Interaction Prediction in Wind Farms Based on SCADA Data" records as 10.64972/dea.2023.v2i4.3795d:54-65 and 10.64972/dea.2022.v1i1.3985d:57-68; no new 10.68406 record appeared in D13's sweep. None of these was read or used.

D8 and D9 independently flagged a cluster of OpenAlex records in small journals under DOI prefixes 10.64972 and 10.68406. Warning signs: publication years (2022, 2023) that predate works they cite, an abstract containing leftover drafting text ("...emphasizeWriting the abstract for the journal..."), the same title appearing twice with different author lists, and exclusively synthetic "engineering-constrained" data; the hosting site refused connection, so none was read in full. They are listed only so they can be recognised and excluded, and nothing in this report relies on them: "Domain-Adaptive DeepONet-GRU Framework for Data-Driven Alarm Flood Reduction and Operator Decision Support from Industrial Process Streams" (https://doi.org/10.64972/dea.2022.v1i2.4227d:94-107); "Freight-Signal-Corridor-Driven Cooperative Speed Guidance Using a DeepONet-GRU Model" (https://doi.org/10.64972/dea.2023.v2i4.3784d:41-53); "DeepONet-Kalman Modeling for Real-Time Parameter Updating in Compressor Digital Twins" (https://doi.org/10.64972/jaat.2024v2.322p27e:374-385); "Porosity Conditioned Branch Encoding for Thermocline Tracking in Packed Bed Thermal Storage Using DeepONet" (https://doi.org/10.68406/jase.2026.vol4iss1na2:16-31); "Causal Aware Feature Fusion DeepONet Mamba Model for eVTOL Vertiport Demand Forecasting" (https://doi.org/10.68406/jsome.2026.vol6iss3ne5:56-68); "DeepONet Model for Elastomer Mullins Effect Parameter Identification with Cyclic Loading History Encoding" (https://doi.org/10.68406/jaci.2026.vol4iss3no14:195-207); "DeepONet-FNO Estimation of a Road Dust Resuspension Intensity Index from Vehicle Trajectory Forcing and Particulate Sensor Data" (https://doi.org/10.68406/seeej.2026.vol4iss1nz7:83-98). A related duplicated title, "Koopman Neural Operator Model for Wake Interaction Prediction in Wind Farms Based on SCADA Data", appears twice with different authors. Keyword searches on names such as "DeepONet-GRU" or "DeepONet-Mamba" will increasingly return records of this kind, so venue screening is needed.

## Nineteen search directions in four rounds, and where each one stopped short

The review was built in four rounds. Rounds one and two (directions D1 to D9) ran on 2026-11-30; round three (D10 to D15) ran on 2026-12-03 and was designed to close the limits the first nine had reported: queries that had not run, forward citations that had been rate-limited, venues outside journals and arXiv, body-text instead of title-and-abstract matching, full-text reads of abstract-only entries, and a systematic sweep of recent arXiv records. Round four (D16 to D19) also ran on 2026-12-03; three of its directions used a built-in browser pane, one tab at a time, with no sign-in, no downloads and no attempt to pass a CAPTCHA, and the fourth reran the failed benchmark queries. In rounds one to three no direction had access to Google Scholar (it redirects automated clients to a bot check), and most publisher pages (ScienceDirect, Springer, Wiley, AIP, IEEE, ACM, Taylor & Francis, SSRN) returned HTTP 403 or login redirects, including for gold open-access articles. In round four IEEE Xplore was the exception: it served full HTML to the browser because the browser's network has institutional access, and a reader without that access would see abstracts only; tables on Xplore are images, so table values were read from screenshots where the entries say so, and Early Access articles have no HTML body. "Full text" usually means the first ~100,000 characters of an arXiv HTML rendering, which cuts off appendices with layer tables, or a PDF converted to text and read by keyword-windowed excerpts. Code repositories were recorded from paper text or READMEs; few were opened beyond the README.

| Direction | Method | Limits stated in the notes |
|---|---|---|
| D1 recurrent / sequence-encoder branch | About 25 web searches (24 queries logged) and about 45 page fetches | Semantic Scholar citation API failed twice (HTTP 429); chaining by web search only; search tool does not strictly honour exact phrases |
| D2 attention / transformer / convolutional encoders | 41 web queries executed | Search budget exhausted; 2 planned queries not run; no citation chaining, Papers with Code or OpenReview |
| D3 autoregressive / time-marching / rollout | 11 web queries, then arXiv listing API and Semantic Scholar "cited by" lists for four seeds | Web budget exhausted after 11 queries (pushforward, temporal bundling, noise-injection queries not run; later run by D10); forward citations of Wang & Perdikaris not obtained (later obtained by D10) |
| D4 causality / memory / history-dependent operators | 30 web queries | Three further queries refused (budget); no systematic forward citation chaining |
| D5 real-data forecasting by domain | 26 web queries across application domains | No citation chaining; several pages blocked |
| D6 input-encoding modifications | 31 web queries, 24 pages fetched | Chaining through search-result lists only; several architecture details tagged "background, not re-verified" |
| D7 surveys, benchmarks, snowballing, recent sweep | 37 web queries | Budget exhausted; OpenReview, GitHub and thesis queries returned nothing (later covered by D12) |
| D8 forward citation chaining via APIs | Whole OpenAlex citing lists of 19 seeds (7,176 unique works) filtered locally by keyword; Crossref, Semantic Scholar and arXiv lookups | 27% of records have no abstract, screened by title only; about 200 citers of Lu et al. not retrieved; full text read for one new paper |
| D9 domain and architecture-name gap search via APIs | Whole DeepONet-mentioning corpus from OpenAlex (2,104 works) and arXiv (878 records) filtered locally | arXiv recall doubtful; generic keywords screened by title only |
| D10 unrun rollout and latent-dynamics queries; Wang & Perdikaris forward citations | 32 of 35 allowed web searches; 11 arXiv API queries; OpenAlex title/abstract searches (29, 56 and 63 works) and citing lists of Wang & Perdikaris (233 of 234 citers), L-DeepONet (243), both DeepM&Mnet papers (321, 214) and B-DeepONet (113); Crossref lookups | A third batch of eight targeted arXiv queries failed with HTTP 429; citing lists of UQDeepONet and the microstructure-autoencoder paper not retrieved (429); three journal-only time-marching papers and TDMD-DeepONet known from abstracts only; the workshop version of Scheduled Temporal Loss Weighting not read |
| D11 unrun memory-operator and sequence-encoder queries | 33 of 35 web searches; nine OpenAlex title/abstract term groups (26 to 177 works each); three combined and sixteen single-term arXiv queries; Crossref and Semantic Scholar for ESN-DeepONet | One combined OpenAlex query abandoned at the anonymous quota; the arXiv "Informer" query unusable (stemmed); eight arXiv title lookups failed (429); forward lists of DeepONet-Grid-UQ and DeepGraphONet not re-pulled; ESN-DeepONet, P-DeepGKAN and the Koric et al. plasticity paper still unreadable; predictor-paper code repositories not opened |
| D12 OpenReview, workshops, GitHub, theses, non-English venues | 23 of 35 web searches; OpenReview API (all 1,115 notes for "deeponet" and 166 for "deeponets" downloaded and filtered); GitHub repository search API (28 queries, 395 repositories filtered); MIT DSpace, HAL, Zenodo, J-STAGE and CyberLeninka searches | OpenReview began returning a browser-verification challenge midway: no OpenReview PDF was read, and 275 forums that matched only through reviews have unresolved titles and decisions; venue-by-venue workshop listings not done; GitHub code search (inside files) needs authentication and was not used; two GitHub queries did not complete; ProQuest not attempted; DiVA, NTNU Open, ETH Research Collection, IDEALS, OATD, NDLTD and figshare unreachable; CNKI, Wanfang and CQVIP not queried directly |
| D13 empty real-data domains and DeepONet-inspired models under other names | 31 of 35 web searches; OpenAlex body-text (fulltext.search) sweep for 15 domain groups and one generic forecasting group (9 to 94 works each); Europe PMC full-text search for six groups; arXiv listing searches | The OpenAlex daily quota ran out before the three benchmark-name body-text queries ran (ETT / Informer / PatchTST family; PEMS / METR-LA / M4 / N-BEATS family; WeatherBench / ERA5); Semantic Scholar snippet search and the arXiv API returned 429 throughout; Google Scholar blocked; the STFO appendix and the Continuous Horizon Forecasting result tables not read |
| D14 full-text upgrades of abstract-only and title-only entries | 93 worklist entries attempted through Unpaywall (72 DOIs), a Semantic Scholar batch lookup, arXiv HTML / ar5iv and repository PDFs; 10 of 35 web searches | 31 upgraded to full text (10 with code), 2 partially, 60 unchanged; OpenAlex unusable (daily budget exhausted); arXiv API 429 throughout, so a planned 50-title sweep did not run; no ResearchGate or author-homepage checks; twenty arXiv entries still abstract-only were not attempted |
| D15 systematic arXiv sweep 2025 to Dec 2026, and surveys | 12 successful arXiv API calls (503 records match "deeponet" over all years; 291 dated 2025-2026), cross-checked against the arxiv.org listing; 403 unique 2025-2026 records screened, 326 not in the earlier report, 101 abstracts and 31 full texts read; 41 arXiv advanced-search queries; 16 of 30 web searches | Six supplementary arXiv API queries failed (429) and were replaced by listing queries; OpenAlex could not be paged past the first 200 results per query; arXiv offers no full-text search, so papers that mention DeepONet only in the body are not covered; several long pages read for the first 100,000 characters only |
| D16 browser pass on open-access papers blocked to automated fetching, OpenReview PDFs and Google Scholar | 34 pages or page groups opened in the built-in browser; 13 IEEE Xplore papers read in full or in large part; 6 pages gave metadata or an abstract only (LED-Net, the Springer chapter, two Kyoto records, OSTI, the TU/e record) | Wiley, ScienceDirect, Taylor & Francis, AIP, SSRN, the Politecnico di Milano repository and OpenReview showed bot checks or CAPTCHAs to the browser as well, so none of the legally open but blocked papers was read; the OJS server returned HTTP 503 (maintenance); the two Kyoto files are under embargo; Google Scholar returned a CAPTCHA on the first "cited by" request; most IEEE image tables not read; six papers read in part; no new paper found |
| D17 rerun of the failed OpenAlex body-text benchmark queries | Three OpenAlex fulltext.search calls attempted; fallbacks: Europe PMC full-text search (2, 0 and 7 hits), CORE v3 metadata search (0, 1 and 1 hits), 11 web searches (about 110 result titles); arXiv PDFs of STFO, Continuous Horizon Forecasting and STONet read from locally extracted text | All three OpenAlex calls failed again with HTTP 429 (keyless daily budget used up) and remain not run; CORE's public endpoint cannot search full text; Semantic Scholar and Google Scholar not retried; STONet's peer-review status, code and one table not established; the STFO DeepONet baseline configuration is documented nowhere; the M-series context length was not found |
| D18 IEEE Xplore browser pass on the remaining IEEE entries and leads | 22 Xplore pages, none blocked: 14 documents read in full or re-read for their tables, 2 abstract-only (Early Access), 3 opened for venue confirmation, 3 search-result pages (one empty) | LED-Net and the WECC paper have no HTML body; table values were read from screenshots of images; the image tables of F13, A18, A8, F4 and M12 were not revisited; only one keyword search returned results (5 hits), so this direction did no systematic search |
| D19 systematic IEEE Xplore full-text keyword search | 44 searches in the "Full Text & Metadata" field, all successful; the base expression deeponet OR "deep operator network" gave 514 records, all screened by title; 67 shortlisted document bodies requested (about 48 returned text) and screened for DeepONet / branch / trunk / history wording | Xplore's download limit tripped after about 60 document reads and access was paused, so the pass stopped: 19 shortlisted documents unread (12 with no HTML body, 7 refused), about 420 of the 514 records screened by title only, no table image read, equation symbols lost in text extraction; the result sets of the two non-DeepONet queries were retrieved but their titles were not screened |

Round three changes how far the absences can be trusted. The earlier zero-hit findings were statements about title-and-abstract matching; D13's body-text sweep and D11's and D15's independent sweeps reproduce them for the named-encoder gaps and the application-domain gaps, and D10 reproduces the absence of pushforward, scheduled-sampling and noise-injection training across three indexes ([OpenAlex API](https://api.openalex.org/works?filter=title_and_abstract.search:deeponet&per-page=1&select=id); [arXiv API](https://export.arxiv.org/api/query?search_query=all:deeponet&start=0&max_results=200&sortBy=submittedDate&sortOrder=descending)). D15 also settles a doubt from round two: arXiv's own index holds only 503 records matching "deeponet", so the earlier figure of about 500 was the true index size and not an artefact of rate limiting. The catalogue still cannot be called exhaustive. Works that use a branch-trunk design without the word DeepONet in title or abstract are found only by accident, as Continuous Horizon Forecasting was (through a body-text query about electricity prices), and the standard-benchmark gap rests on weaker evidence than the domain gaps.

Round four tested two assumptions, and both failed in part. The first was that a real browser would get past the HTTP 403 responses that automated fetching had received. It did not: the publishers' bot services challenged the built-in browser as well, and only hosts without such a service (IEEE Xplore, Springer landing pages, the Kyoto repository, OSTI, the TU/e portal, Unpaywall) responded normally ([OpenReview](https://openreview.net/forum?id=JkYRGD09ez)). The second was that the benchmark body-text queries would run on a second attempt; they returned HTTP 429 again. What round four did deliver is IEEE coverage. D16 read thirteen abstract-only items on Xplore (eleven catalogue entries and two of the four papers in F2), D18 read seven more worklist items and re-read the image tables of six entries, and D19 ran a full-text keyword search whose yield was three new in-scope papers from 514 full-text hits, none of them with "DeepONet" in its title, beside about 45 DeepONet application papers that were already known or were excluded. The D19 notes draw two inferences from this: IEEE coverage was already fairly good for papers that name DeepONet in the title, so the remaining gap is of the hidden, body-text-only kind; and most full-text co-occurrences of "DeepONet" with LSTM, forecasting or time-series terms are citations or baseline mentions, with the history-window pattern a small minority among the roughly 100 DeepONet-using IEEE papers seen.

What remains undone after round four, stated plainly. **(a) Publisher bot checks did not clear in the browser.** ScienceDirect (a CAPTCHA on two attempts, after which its other items were not opened), Wiley, AIP, Taylor & Francis, SSRN and the Politecnico di Milano repository all challenged the built-in browser, so the papers that are open access or have an open copy remain unread and need a person to open them by hand and complete the human check: the stratospheric LSTM/BiLSTM-DeepONet paper (R11, Wiley, gold open access); S-DeepONet on the 3W oil-well data (R18; https://ojs.sba.org.br/index.php/cba/article/download/5998/5345; the OJS server returned HTTP 503, "in maintenance", again); the cascade FNO-DeepONet (A13), FiLM-conditioned operators (A26), Hybrid-DeepONet (H9), the Markov DeepONet dam-break comparison (T12) and the S-DeepONet plasticity paper (R4), all open on ScienceDirect; the physics-informed DeepONet flood-forecasting paper (Taylor & Francis, gold open access); SWIN-DeepONet (A17, https://openreview.net/pdf?id=JkYRGD09ez); the Brancato et al. battery paper (Unpaywall confirms a CC BY repository copy at the Politecnico di Milano, reached through https://hdl.handle.net/11311/1301113); the piezoelectric-dynamics PDF on the TU/e portal (https://research.tue.nl/p/file/document/348164852/APL_Operator.pdf, which opened as a save dialog; C9 had already been read from the TU Delft copy); the bronze accepted manuscripts of the solar-thermal forecaster (H8) and DeepOMamba (P4) on ScienceDirect; and the ACM BuildSys poster (M18). Still unread and closed: ESN-DeepONet, DeepOMamba, P-DeepGKAN, FMD, TFD, DON-WP, LED-Net, Hybrid-DeepONet, Recursive DeepONet, Osorio et al. 2021 and the gas-turbine Transformer DeepONet. The two Kyoto University repository records for the vehicle-bridge papers leave this list: their 401 responses were embargoes, until 2027-10-07 and 2028-07-15, not bot blocks. **(b) OpenReview and Google Scholar hit verification gates.** OpenReview put the first forum page behind a browser verification that offers only "complete the check" or "sign in", so no PDF, decision or review was read for TimeOperator, the RLNO submission, Pseudo-DeepONet, SWIN-DeepONet, the Argo-float paper, GAPONet or the building-thermal paper, and the titles behind the review-only forums in which a DeepONet baseline scores below a last-value baseline are still unresolved. Google Scholar showed the S-DeepONet record (198 citations) and then a CAPTCHA page on the first "cited by" request, so no citing-paper titles were obtained for S-DeepONet or for the original DeepONet paper. **(c) The three OpenAlex body-text benchmark queries are still not run.** They failed in round three and again, with HTTP 429, in round four; they need a rerun after midnight UTC before anything else uses the shared budget, or an OpenAlex API key, and they are the direct test of whether a DeepONet row exists in some ETT, PEMS, M4 or WeatherBench table. **(d) The systematic IEEE Xplore search stopped early.** It screened 514 full-text records by title, but after about 60 document reads in a short period Xplore answered HTTP 401 and showed the banner "You have reached the limit of download so IEEE Xplore has automatically paused access"; access was paused for an unknown duration, and the pass stopped without retrying. Nineteen shortlisted documents are unread (listed under the round-four leads), about 420 of the 514 records were screened by title only, no table image was read for the three new papers, and equation symbols are missing (PIAN's number of past windows, the meaning of s = 5 in ATT-DeepONet, C-PIDDONet's step sizes and horizon). Future passes should open at most a few dozen documents per session and space them out. **(e) The two non-DeepONet Xplore queries were retrieved but not screened**: "operator learning" AND forecasting (112 records) and "neural operator" AND "time series" (207 records), both excluding the DeepONet wording. By construction they cannot contain a paper that says "DeepONet" anywhere in its text, but they could contain branch-trunk models under other names. Still open from earlier rounds: arXiv PDFs that were simply not read include Zheng et al. (C13, arXiv 2205.03508), He et al. (arXiv 2306.03645) and the abstract-only arXiv entries listed by D14 as not attempted (A23, A24, M1, M2, M8, M9, C14, C16, V6, V8, V9, V10, U2, U3, U4, U6, T25, T26, T27); the STFO appendix and the Continuous Horizon Forecasting tables, formerly on this list, were read by D17. Appendix B of the dredging thesis, which holds the comparison against classical DeepONet and MIONet, is in an open PDF and was not read. The IEEE image tables of F13, A18, A8, F4 and M12 were not revisited, F14's sampling interval and its baseline numbers (figures only) are missing, and the DeepONet baseline configurations of STFO and of the refrigerant-circuit paper are documented nowhere that was read; for STFO, only the authors or baseline code in the STBP repository would settle it. Sources never attempted or never reachable: **ProQuest** and the Chinese databases **CNKI**, Wanfang and CQVIP were not queried; Semantic Scholar was not retried in round four; DiVA and several other thesis repositories refused automated access; GitHub code search inside files was not used. P-DeepGKAN's accepted manuscript is embargoed until February 2028 and ESN-DeepONet has no open copy, so the only TCN and echo-state candidates cannot be resolved without a subscription.

## Conclusion

Four rounds of search have converged on a picture that further searching is unlikely to change: the literature has a default recipe (a lookback window through an MLP, recurrent or convolutional branch; a lead-time or horizon basis in the trunk; all horizons emitted in one pass), the forecasting community has now rediscovered the same factorisation without the DeepONet name, and nobody has tested it properly on measured data. The full-text round matters most for what it removed. ScaleONet, the best-looking example of an LSTM branch with a timestamp trunk, turned out to feed a length-1 sequence of future drivers; the tunnel-settlement paper turned out to be synthetic; the "ten times better than LSTM" ship-motion claim came with an LSTM win on pitch. After those corrections, the design slot that the thesis question targets (a sequence-encoder branch queried at a continuous future lead time, trained and tested on measured targets, with a baseline table) is occupied by one preprint on the M-series, whose encoder-level tables show no branch encoder dominating and a result against ETS and ARIMA that depends on the metric; by the dengue forecaster, a convolutional branch with cross-attention fusion tested on 24 months of surveillance data with a single seed; by STONet, an unpublished 2022 preprint with no DeepONet baseline; and by one foundation-model paper known from its abstract and reviews.

The evidence also says where the leverage is and is not. On smooth measured signals a heavier branch encoder buys little: the traffic near-tie, the water-quality tie, TRON's regression baseline, the oil-well classification and the soil-moisture loss to an MLP all point the same way, and the two simulated comparisons with waveform inputs show an MLP branch beating LSTM and GRU. The gains that do appear on real data come from what is fed in (an exogenous forecast in the branch, a history the DeepONet in the water-quality study was not given), from the trunk (a horizon basis with Fourier and learned terms, a per-step local trunk), and from robustness to corrupted inputs. Round four adds the content of the trunk and the fusion rule to that list: the designs that report the largest gains over a plain DeepONet put something other than a coordinate into the trunk (future controls, the current state, a conditioning vector) or replace the dot product by a learned fusion, but each does so on simulated data or without the ablation that would isolate the change. For a real-data forecasting DeepONet the best-supported starting point is therefore a history branch kept separate from known-future inputs, a lead-time trunk with periodic features, bundled multi-step output instead of long autonomous rollout, a cheap uncertainty wrapper, and an input window matched to the baselines'. The contribution still open is the controlled experiment itself: the same measured dataset, the same trunk and fusion, MLP against recurrent against attention branches, a lookback ablation, and a PatchTST-class baseline, with the plain-DeepONet baseline's configuration written down, which the two most favourable tables recovered in round four lack. If rollout is needed, a second open experiment is to port the loss-weight schedule and input-noise comparison from the FNO study to a DeepONet, since none of those training schemes has been reported on one.
