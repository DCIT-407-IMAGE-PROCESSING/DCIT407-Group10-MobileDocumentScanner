# Data, annotation and real-photo results

## Datasets
| Dataset | Source | Licence of the photos / images | Size | Used for |
|---|---|---|---|---|
| Synthetic | `src/synthetic.py`, seed 0 | ours | 30 images, 1280 x 960 | all four stages, with exact ground truth |
| Real photos | photographed by Sonnypapa | ours | 22 images, 675 x 899 | corner detection |

## Synthetic data
Each image is a rendered A4 text page (850 x 1202) placed on a plain grey background through a
random perspective transform, with a linear shadow and Gaussian noise. The generator saves the
true corners, the flat page and the true binary page. It is an easy set (plain background,
printed text of one font, mild lighting).

## Real photos
24 photos were taken with [phone model] of one printed document, a GE microwave quick guide, which
contains no personal information. The guide's text and logo belong to its publisher.
22 are used: normal 5, shadow 4, cluttered 3, white on white 3, curled 3, occluded 3, angled 1.
Two steeply angled photos were left out because page corners lie at or beyond the frame edge.
The photos reached the evaluation through a Word-exported PDF, which reduced them to 899 x 675.
They were rotated 90 degrees clockwise and re-saved.

## Annotation method
The four corners of each photo were marked by eye by an AI assistant (Claude) on enlarged crops,
without seeing any detector output, and stored as top-left, top-right, bottom-right, bottom-left.
[Sonnypapa: state here whether you checked them against `results/real_corner_check.jpg`.]
Hidden and curled corners were placed where the page edges would meet. Accuracy was not measured;
expect a few pixels, and more (about 10 px) for the bottom-right corner in the white-on-white photos.

## Metrics
- Corner error: mean distance in pixels between the four predicted and true corners.
- IoU: overlap of the predicted and true quadrilaterals. Success means IoU >= 0.9.
- PSNR, SSIM and F-measure need a true flat page, so they are reported on synthetic data only.

## Results on real photos
| Method | Quadrilateral found | Success | Median error (px) | Mean IoU |
|---|---|---|---|---|
| Contour (OpenCV) | 18/22 | 15/22 (68%) | 2.8 | 0.748 |
| Hough | 19/22 | 19/22 (86%) | 2.9 | 0.851 |
| Default pipeline (contour, then brightness fallback) | 22/22 | 15/22 (68%) | 3.1 | 0.867 |

The pipeline's last step is to use the whole frame; no photo here needed it.

| Condition | Photos | Contour | Hough | Pipeline |
|---|---|---|---|---|
| Normal | 5 | 5 | 5 | 5 |
| Shadow | 4 | 4 | 4 | 4 |
| Cluttered | 3 | 3 | 3 | 3 |
| Curled | 3 | 3 | 3 | 3 |
| Occluded corner | 3 | 0 | 3 | 0 |
| White on white | 3 | 0 | 0 | 0 |
| Angled | 1 | 0 | 1 | 0 |

## What the results show
- Synthetic success was 30/30 for both contour and Hough; on real photos it fell to 68% and 86%.
- White on white defeated every method, as in the simulated test.
- Hough recovered all three covered corners, which the contour method did not.
- The fallback always returns a shape, but in the four photos where it ran, IoU stayed below 0.9.
- The curled photos passed, but only the corner tips were folded, a milder case than the
  simulated curl where Hough failed completely.

## Limitations
One document, mostly one dark surface, and groups of near-identical shots, so the 22 photos are
not independent samples. There are no low-light photos and only one angled photo. Differences of
about a pixel between methods are within annotation uncertainty.
