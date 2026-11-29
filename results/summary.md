# Milestone 2 results (validation split, 104 held-out boards)

## Defect-type classification (459 val patches)

| model                                     |   accuracy |   macro_f1 |   missing_hole |   mouse_bite |   open_circuit |   short |   spur |   spurious_copper |   latency_ms |   train_min |
|:------------------------------------------|-----------:|-----------:|---------------:|-------------:|---------------:|--------:|-------:|------------------:|-------------:|------------:|
| M1 · HOG/LBP/HSV + SVM                    |      0.911 |      0.912 |          1     |        0.847 |          0.946 |   0.942 |  0.822 |             0.914 |       nan    |         0.9 |
| M1 · HOG/LBP/HSV + Random Forest          |      0.9   |      0.898 |          0.993 |        0.833 |          0.872 |   0.942 |  0.819 |             0.93  |       nan    |         2.8 |
| M2 · ResNet-18 from scratch               |      0.998 |      0.998 |          1     |        0.993 |          0.993 |   1     |  1     |             1     |         3    |        13.1 |
| M2 · ResNet-18 ImageNet, frozen           |      0.867 |      0.868 |          1     |        0.8   |          0.947 |   0.872 |  0.698 |             0.889 |         3.17 |        10.9 |
| M2 · ResNet-18 ImageNet, fine-tuned       |      0.998 |      0.998 |          1     |        0.993 |          0.993 |   1     |  1     |             1     |         2.99 |        15.1 |
| M2 · EfficientNet-B0 ImageNet, fine-tuned |      0.998 |      0.998 |          1     |        0.993 |          0.993 |   1     |  1     |             1     |         4.05 |        17.9 |
