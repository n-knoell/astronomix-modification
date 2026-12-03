# Obliquity attribution tables (adv 104^3, aniso 96^3, B = 3.24 uG, beta = 3.31, theta_crit = 45 deg, w = 10 deg)

## Observables (forward runs)

| config | B | O_cloud on | O_cloud off | on/off | O_rest on | O_rest off | on/off |
|---|---|---|---|---|---|---|---|
| adv | par | 0.347 | 0.5001 | 0.694 | 1.491 | 4.956 | 0.301 |
| adv | perp | 0.05512 | 0.5001 | 0.110 | 1.579 | 4.956 | 0.319 |
| aniso | par | 0.1044 | 0.1624 | 0.643 | 0.3354 | 1.017 | 0.330 |
| aniso | perp | 0.07569 | 0.1145 | 0.661 | 0.3535 | 1.031 | 0.343 |

aniso par forward at 104^3 vs 96^3: O_cloud 0.1115 vs 0.1044, O_rest 0.34 vs 0.3354
  FD dlnO/dtheta_crit: cloud +1.1522 vs +1.1692, rest +2.4070 vs +2.4494
  FD dlnO/dln w: cloud -0.0357 vs -0.0320, rest +0.0488 vs +0.0524

## Parameter derivatives: reverse-mode AD vs central FD (dlnO/dtheta_crit per rad, dlnO/dln w)

| config | B | obs | AD dθ | FD ε=0.03 | FD ε=0.01 | AD dln w | FD ε=0.1 | FD ε=0.03 |
|---|---|---|---|---|---|---|---|---|
| adv | par | O_cloud | +1.3423 | +1.3455 | +1.3499 | -0.0511 | -0.0528 | -0.0529 |
| adv | par | O_rest | +2.5099 | +2.5300 | +2.5310 | +0.0664 | +0.0584 | +0.0581 |
| adv | perp | O_cloud | +4.1570 | +4.1402 | +4.1480 | +0.4197 | +0.4203 | +0.4203 |
| adv | perp | O_rest | +2.4788 | +2.4957 | +2.4979 | +0.0464 | +0.0383 | +0.0379 |
| aniso | par | O_cloud | +1.0551 | +1.1682 | +1.1692 | -0.0318 | -0.0319 | -0.0320 |
| aniso | par | O_rest | +2.3370 | +2.4479 | +2.4494 | +0.0602 | +0.0527 | +0.0524 |
| aniso | perp | O_cloud | +1.6283 | +1.7342 | +1.7374 | -0.0540 | -0.0597 | -0.0583 |
| aniso | perp | O_rest | +2.3075 | +2.4198 | +2.4194 | +0.0449 | +0.0377 | +0.0371 |

## Region split of the attribution: AD sum vs FD of a +-10 % zeta change in the region

| config | B | obs | cloud AD / FD | rim AD / FD | outside AD / FD | sum a |
|---|---|---|---|---|---|---|
| adv | par | O_cloud | 0.9303 / 0.9246 | 0.0000 / -0.0000 | 0.0308 / 0.0409 | 0.9611 |
| adv | par | O_rest | 0.0001 / 0.0001 | 0.0000 / -0.0000 | 0.9906 / 1.0085 | 0.9908 |
| adv | perp | O_cloud | 0.9342 / 0.9338 | 0.0000 / -0.0000 | 0.0361 / 0.0352 | 0.9703 |
| adv | perp | O_rest | 0.0000 / 0.0000 | 0.0000 / -0.0000 | 0.9900 / 1.0081 | 0.9900 |
| aniso | par | O_cloud | 0.0448 / 0.0447 | 0.0000 / -0.0001 | 0.8760 / 0.9256 | 0.9208 |
| aniso | par | O_rest | 0.0021 / 0.0021 | 0.0000 / -0.0000 | 0.9224 / 0.9833 | 0.9244 |
| aniso | perp | O_cloud | 0.0455 / 0.0453 | 0.0000 / 0.0001 | 0.8366 / 0.9063 | 0.8821 |
| aniso | perp | O_rest | 0.0008 / 0.0007 | 0.0000 / 0.0000 | 0.9217 / 0.9819 | 0.9224 |
