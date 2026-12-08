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

# Faza 3: + shtresa e fshehur (sep-CMA), duke filluar nga rover-i më i mirë i fazës 2
py experiments/run_masks.py --free masks+output+hidden --diagonal --sigma 0.2 --start results/output_s2/best_rover.npy --scenarios all --seed 2 --max-evals 400 --workers 5 --out results/hidden_s2

# Krahasimi dhe figurat
py experiments/validate.py results/output_s2/best_rover.npy results/hidden_s2/best_rover.npy
py analysis/plots.py
py analysis/trajectories.py results/output_s2/best_rover.npy
```

## Rezultatet
Të gjitha të vlerësuara në të njëjtin kompjuter, në 30 skenarë. Fazat 1 dhe 2 me 3 seed-e secila.

| Rover | Vlera të optimizuara | Fitness | Mostra të arritura | Ndryshimi |
|---|---|---|---|---|
| Rover-i shembull i ESA-s | – | 7.984 | 0/30 | – |
| Faza 1: maskat | 484 | 7.029 ± 0.092 | 1–2 | −12.0% |
| Faza 2: maskat + shtresa e daljes | 566 | **4.446 ± 0.167** | **7–11** | **−44.3%** |
| Faza 3: + shtresa e fshehur (1 run) | 3 806 | 4.208 | 9/30 | −47.3% |

Rover-i më i mirë: **4.208**, 9/30 mostra (faza 3, seed 2, duke filluar nga më i miri i fazës 2).

![Konvergjenca](figures/convergence.png)

## Gjetjet kryesore
- **Kufiri ishte te drejtimi i rover-it, jo te maskat.** Analiza e rover-it shembull tregoi që ai lëviz,
  por jo drejt mostrës. Shtresa e daljes (82 numra) dha 37% përmirësim mbi fazën 1.
- **Maskat ndryshuan vetëm 3–5%** ndaj shembullit, kështu që struktura e tyre vjen nga ESA.
  Megjithatë, kjo mjaftoi për 12% përmirësim, sepse fitness-i është shumë i ndjeshëm ndaj maskave.
- **Fitimet më të mëdha erdhën nga skenarët e shkurtër.** P.sh. Harta 4, Skenari 5: 36.6 → 2.1.
- **Kërkimi në 6 skenarë çon në overfitting:** rezultat më i mirë në 6 dhe më i keq në 30.
  Prandaj çdo rover vlerësohet në të 30 skenarët.
- **Faza 3 dha një përmirësim të vogël:** provat e shkurtra (113 dhe 197 vlerësime) nuk gjetën asgjë më të mirë,
  por një run i plotë (421 vlerësime) e uli rezultatin nga 4.29 në 4.21. Përmirësimi u gjet herët dhe
  pastaj kërkimi ngeci, gjë që tregon një peizazh të ashpër. Me një seed të vetëm, ky rezultat duhet konfirmuar.
- **Platforma ka rëndësi:** i njëjti rover jep 7.979 në Colab dhe 7.984 në Windows,
  prandaj të gjitha krahasimet bëhen në të njëjtin kompjuter.

![Ndryshimi i maskave](figures/mask_change_output_s2.png)
*Rreshti i parë: maskat e shembullit; i dyti: maskat e evoluara; i treti: ndryshimi (3–5%).*

![Trajektoret](figures/trajectories_output_s2.png)
*Gri: rover-i shembull; e kuqe: rover-i i fazës 2. ✓ = mostra u arrit.*

## Kompleksiteti
Shënimet: S = 30 skenarë, T ≤ 500 hapa simulimi, W ≈ 18 600 pesha të rrjetit,
n = numri i vlerave që optimizohen (484 / 566 / 3 806), λ = madhësia e popullatës, p = procese paralele.

Një vlerësim i fitness-it simulon 30 skenarë, me një kalim të rrjetit për çdo hap: **O(S · T · W)**.
Kjo pjesë dominon gjithçka tjetër.

| Pjesa | Koha | Hapësira |
|---|---|---|
| Një vlerësim (30 skenarë) | O(S·T·W) | O(W) |
| Një iterim i CMA-ES | λ vlerësime: O(λ·S·T·W / p) + O(λ·n²) për kampionimin | O(n²) |
| Një iterim i sep-CMA (faza 3) | O(λ·S·T·W / p) + O(λ·n) | O(n) |
| Paralelizmi | koha e vlerësimeve pjesëtohet me p (p = 5) | p kopje të modelit |

- **Pse sep-CMA në fazën 3:** me n = 3 806, matrica e plotë e kovariancës do të kishte
  3 806² ≈ 14.5 milion vlera dhe një dekompozim O(n³). sep-CMA mban vetëm diagonalen: O(n).
- **Madhësia e popullatës** rritet ngadalë me n (λ = 4 + ⌊3 ln n⌋): 22, 23 dhe 28 për tri fazat,
  kështu që kostoja e një iterimi mbetet afërsisht e njëjtë edhe kur n rritet 8 herë.
- **Kërkimi në 6 skenarë** e ul koston e vlerësimit 5 herë (S = 6), por çon në overfitting (shih më lart).
- Optimizimi nuk ka garanci se sa vlerësime duhen për një cilësi të caktuar, prandaj matet me buxhet vlerësimesh.

## Ide të provuara dhe të refuzuara
| Ideja | Rezultati | Përfundimi |
|---|---|---|
| Kërkimi në 6 skenarë (një për hartë) | më mirë në 6, më keq në 30 | overfitting, prandaj kërkimi bëhet në të 30 |
| Faza 3 me buxhet të shkurtër (113 dhe 197 vlerësime) | asnjë përmirësim mbi 4.29 | buxheti ishte shumë i vogël |
| Rafinim pas fazës 3 (σ = 0.3 dhe 0.5, rreth 740 vlerësime) | asnjë përmirësim mbi 4.208 | kërkimi ka ngecur në një optimum lokal |
| Vetëm maskat (faza 1) | 7.029 | kufiri është te drejtimi i rover-it, jo te maskat |

Rezultatet negative tregojnë që rreth **4.21** CMA-ES ngec. Një hap i mëtejshëm do të ishte
një algoritëm me një pikë, p.sh. (1+1)-ES, ose ndarja e problemit sipas skenarëve.

## Burimet
Simulatori, hartat dhe rover-i shembull janë të ESA Advanced Concepts Team
(https://github.com/esa/SpOC2). Shih `ATTRIBUTION.md`.

## Autorja
Florentina Dervishaj – Universiteti i Prishtinës, lënda: Dizajni dhe Analiza e Algoritmeve
