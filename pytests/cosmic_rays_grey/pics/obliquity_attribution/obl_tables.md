# Obliquity attribution tables (adv 256^3, aniso 256^3, B = 3.24 uG, beta = 3.31, theta_crit = 45 deg, w = 10 deg)

## Observables (forward runs)

| config | B | O_cloud on | O_cloud off | on/off | O_rest on | O_rest off | on/off |
|---|---|---|---|---|---|---|---|
| adv | par | 1.575 | 2.015 | 0.782 | 1.762 | 5.842 | 0.302 |
| adv | perp | 0.1749 | 2.015 | 0.087 | 1.888 | 5.842 | 0.323 |
| aniso | par | 0.2113 | 0.4641 | 0.455 | 0.4152 | 1.156 | 0.359 |
| aniso | perp | 0.07968 | 0.08377 | 0.951 | 0.4349 | 1.172 | 0.371 |

aniso par forward at 104^3 vs 256^3: O_cloud 0.1115 vs 0.2113, O_rest 0.34 vs 0.4152
  FD dlnO/dtheta_crit: cloud +1.1522 vs +1.6497, rest +2.4070 vs +2.2639
  FD dlnO/dln w: cloud -0.0357 vs -0.0277, rest +0.0488 vs +0.0188

## Parameter derivatives: reverse-mode AD vs central FD (dlnO/dtheta_crit per rad, dlnO/dln w)

| config | B | obs | AD dθ | FD ε=0.03 | FD ε=0.01 | AD dln w | FD ε=0.1 | FD ε=0.03 |
|---|---|---|---|---|---|---|---|---|
| adv | par | O_cloud | +0.7552 | +0.7408 | +0.7396 | -0.0501 | -0.0489 | -0.0487 |
| adv | par | O_rest | +2.3964 | +2.3886 | +2.3893 | +0.0630 | +0.0569 | +0.0565 |
| adv | perp | O_cloud | +3.3763 | +3.2843 | +3.2788 | +0.3058 | +0.3137 | +0.3109 |
| adv | perp | O_rest | +2.3394 | +2.3288 | +2.3293 | +0.0407 | +0.0349 | +0.0346 |
| aniso | par | O_cloud | +1.4566 | +1.6458 | +1.6497 | -0.0425 | -0.0292 | -0.0277 |
| aniso | par | O_rest | +2.0779 | +2.2641 | +2.2639 | +0.0158 | +0.0192 | +0.0188 |
| aniso | perp | O_cloud | +0.3449 | +0.6346 | +0.6341 | -0.1704 | -0.1701 | -0.1697 |
| aniso | perp | O_rest | +2.0808 | +2.2821 | +2.2834 | +0.0014 | +0.0062 | +0.0069 |

## Region split of the attribution: AD sum vs FD of a +-10 % zeta change in the region

| config | B | obs | cloud AD / FD | rim AD / FD | outside AD / FD | sum a |
|---|---|---|---|---|---|---|
| adv | par | O_cloud | 0.9424 / 0.9304 | 0.0246 / 0.0253 | 0.0096 / 0.0025 | 0.9766 |
| adv | par | O_rest | 0.0022 / 0.0022 | 0.0055 / 0.0055 | 0.9871 / 0.9921 | 0.9948 |
| adv | perp | O_cloud | 0.5785 / 0.5725 | 0.3930 / 0.3689 | 0.0106 / -0.0077 | 0.9822 |
| adv | perp | O_rest | 0.0001 / 0.0001 | 0.0023 / 0.0023 | 0.9929 / 0.9959 | 0.9953 |
| aniso | par | O_cloud | 0.1019 / 0.0971 | 0.0082 / 0.0067 | 1.0102 / 1.0486 | 1.1204 |
| aniso | par | O_rest | 0.0082 / 0.0080 | 0.0020 / 0.0023 | 0.9695 / 1.0393 | 0.9797 |
| aniso | perp | O_cloud | 0.0667 / 0.0659 | -0.0355 / -0.0376 | 0.7406 / 0.8853 | 0.7718 |
| aniso | perp | O_rest | 0.0012 / 0.0012 | 0.0007 / 0.0007 | 0.9893 / 1.0567 | 0.9912 |
