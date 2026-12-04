# Morphing Rovers – optimizimi hap pas hapi me CMA-ES

Projekt kursi i bazuar në sfidën **SpOC 2: Morphing Rovers** të ESA-s.

Një rover që ndryshon formën duhet të arrijë mostrën në 30 skenarë në Mars.
Rover-i përshkruhet nga 19 133 numra (4 maska, rrjeti neural, 7 numra të plotë)
dhe optimizohet hap pas hapi me CMA-ES, duke filluar nga rover-i shembull i ESA-s.

## Si funksionon rover-i
- **4 maska 11×11:** secila përshkruan terrenin ku ajo formë ecën shpejt. Në çdo hap, simulatori e krahason
  maskën me terrenin poshtë rover-it; sa më shumë t'i ngjajë, aq më e madhe shpejtësia (0–1).
- **Rrjeti neural** sheh hartën 89×89 rreth rover-it dhe 9 vlera të gjendjes (shpejtësia, drejtimi drejt mostrës,
  distanca, forma aktuale...). Nxjerr dy vlera: sa të kthehet (deri në 45° për hap) dhe a ta ndërrojë formën.
  Rrjeti vendos **kur** ndërrohet forma; simulatori zgjedh **cilën**, atë që i ngjan më shumë terrenit.
- **Fitness-i** për çdo skenar është `(T / Tmin) · (1 + d / d0)`: koha e përdorur kundrejt kohës minimale,
  e shumëzuar me (1 + distanca e mbetur në raport me atë fillestare). Rezultati është mesatarja në 30 skenarë;
  sa më i ulët, aq më mirë.

## Instalimi
Kërkon Python 3.13 (në Windows edhe [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) për PyTorch).

```
git clone https://github.com/FlorentinaDervishaj/MorphingRovers.git
cd MorphingRovers
py -m pip install -r requirements.txt       # Linux/macOS: python3 -m pip install -r requirements.txt
py -m pytest -q                              # duhet: 13 passed
```

## Struktura
```
src/            chromosome.py (ndarja e rover-it), evaluate.py (vlerësimi), parallel.py (paralelizmi)
experiments/    run_masks.py (kërkimi me CMA-ES), validate.py (krahasimi i rover-ave),
                timing.py (kontrolli i skedarëve), baseline.py (analiza e rover-it shembull)
analysis/       plots.py (konvergjenca, maskat), trajectories.py (trajektoret)
tests/          testet, përfshirë krahasimin me kodin e ESA-s
results/        rezultatet e çdo run-i (config.json, log.csv, final.json, best_rover.npy)
figures/        figurat për raportin
```

## Ekzekutimi
```
py experiments/timing.py         # kontrollon skedarët dhe mat një vlerësim
py experiments/baseline.py       # analiza e rover-it shembull për çdo skenar

# Faza 1: vetëm maskat
py experiments/run_masks.py --scenarios all --seed 1 --workers 5 --out results/masks_all_s1

# Faza 2: maskat + shtresa e daljes, duke filluar nga rover-i më i mirë i fazës 1
py experiments/run_masks.py --free masks+output --start results/masks_all_s2/best_rover.npy --scenarios all --seed 1 --workers 5 --out results/output_s1

# Faza 3: + shtresa e fshehur (sep-CMA)
py experiments/run_masks.py --free masks+output+hidden --diagonal --sigma 0.2 --start results/output_s2/best_rover.npy --scenarios all --seed 1 --max-evals 200 --workers 5 --out results/hidden_s1_small

# Krahasimi dhe figurat
py experiments/validate.py results/output_s2/best_rover.npy
py analysis/plots.py
py analysis/trajectories.py results/output_s2/best_rover.npy
```

## Rezultatet
Të gjitha të vlerësuara në të njëjtin kompjuter, në 30 skenarë, me 3 seed-e për fazë.

| Rover | Vlera të optimizuara | Fitness | Mostra të arritura | Ndryshimi |
|---|---|---|---|---|
| Rover-i shembull i ESA-s | – | 7.984 | 0/30 | – |
| Faza 1: maskat | 484 | 7.029 ± 0.092 | 1–2 | −12.0% |
| Faza 2: maskat + shtresa e daljes | 566 | **4.446 ± 0.167** | **7–11** | **−44.3%** |
| Faza 3: + shtresa e fshehur | 3 806 | pa përmirësim | – | – |

Rover-i më i mirë: **4.290**, 7/30 mostra (faza 2, seed 2).

![Konvergjenca](figures/convergence.png)

## Gjetjet kryesore
- **Kufiri ishte te drejtimi i rover-it, jo te maskat.** Analiza e rover-it shembull tregoi që ai lëviz,
  por jo drejt mostrës. Shtresa e daljes (82 numra) dha 37% përmirësim mbi fazën 1.
- **Maskat ndryshuan vetëm 3–5%** ndaj shembullit, kështu që struktura e tyre vjen nga ESA.
  Megjithatë, kjo mjaftoi për 12% përmirësim, sepse fitness-i është shumë i ndjeshëm ndaj maskave.
- **Fitimet më të mëdha erdhën nga skenarët e shkurtër.** P.sh. Harta 4, Skenari 5: 36.6 → 2.1.
- **Kërkimi në 6 skenarë çon në overfitting:** rezultat më i mirë në 6 dhe më i keq në 30.
  Prandaj çdo rover vlerësohet në të 30 skenarët.
- **Faza 3 nuk solli përmirësim në provat e shkurtra** (σ = 0.2, 113 vlerësime; σ = 1.0, 197 vlerësime në Colab).
  Edhe ndryshimet e vogla të rrjetit japin rreth 4.55 kundrejt 4.29, gjë që tregon një peizazh të ashpër
  të fitness-it. Kjo nuk provon që shtresa e fshehur nuk mund të ndihmojë me buxhet më të madh.
- **Platforma ka rëndësi:** i njëjti rover jep 7.979 në Colab dhe 7.984 në Windows,
  prandaj të gjitha krahasimet bëhen në të njëjtin kompjuter.

![Ndryshimi i maskave](figures/mask_change_output_s2.png)
*Rreshti i parë: maskat e shembullit; i dyti: maskat e evoluara; i treti: ndryshimi (3–5%).*

![Trajektoret](figures/trajectories_output_s2.png)
*Gri: rover-i shembull; e kuqe: rover-i më i mirë. ✓ = mostra u arrit.*

## Burimet
Simulatori, hartat dhe rover-i shembull janë të ESA Advanced Concepts Team
(https://github.com/esa/SpOC2). Shih `ATTRIBUTION.md`.

## Autorja
Florentina Dervishaj – Universiteti i Prishtinës, lënda: Dizajni dhe Analiza e Algoritmeve
