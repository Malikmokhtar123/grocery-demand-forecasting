# Speaking script (matches the video, about 2:45)

**Slide 1, title**
Hi, I'm Malik Mokhtar. My project is deep learning for item-level grocery demand forecasting.

**Slide 2, the problem**
Every day, a grocery store has to guess how much of each item to order. Too little and the shelf is empty, too much and the food goes bad. So my task is: take an item's last sixteen weeks of sales, plus its price and the calendar, and predict its sales for each of the next twenty-eight days.

**Slide 3, dataset**
I used Walmart's M5 dataset, and kept the food category in the three Texas stores. That's about forty-three hundred item and store pairs, with five years of daily sales, plus holidays, SNAP benefit days, and prices. It's really sparse. Half the item days in the test month sold nothing. I split by time, with the last four weeks held out for testing.

**Slide 4, existing work**
In the M5 competition, gradient-boosted trees like LightGBM took most of the top spots. The Temporal Fusion Transformer paper was designed for exactly this mix of inputs. I used PyTorch, LightGBM, and pandas, but no forecasting library or pretrained model.

**Slide 5, my work**
Everything else I built myself. The TFT from scratch, following the paper, plus an LSTM encoder-decoder and an MLP, trained with a Tweedie loss for zero-heavy sales. And the data pipeline, two LightGBM baselines, the evaluation code, and the ablations.

**Slide 6, results**
Here are the test results, and lower is better. The recursive LightGBM had the best weighted error, at 0.82. The TFT and LSTM both scored 0.84, about three percent behind, but the TFT had the lowest average error per item. All of them easily beat the seasonal naive.

**Slide 7, analysis**
So why didn't deep learning win? The test month sold eight percent more than the month before, and all three neural models forecast about twelve percent too low. On steady sellers, the TFT was the most accurate model. But on mostly-zero items, a moving average did just as well.

**Demo, terminal**
Now the demo. This command loads the trained TFT, and forecasts the next twenty-eight days for one item, right next to what actually sold.

**Demo, dashboard**
The dashboard does the same for each store's top sellers. Black is actual sales, and each color is a model. I can turn models on and off, switch stores, and search for an item. On the right is this item's error, the overall leaderboard, and the inputs the TFT relies on most.

**Slide 9, takeaways**
On this data, a well-tuned LightGBM is still the one to beat, but the TFT came close. Next, I'd retrain on the latest weeks and try blending the two. Thanks for watching.

## Numbers you might get asked about

| Model | WRMSSE | MAE | RMSE | MAPE (store x dept) |
|---|---|---|---|---|
| Seasonal naive | 1.075 | 1.404 | 3.00 | 18.0% |
| Moving average (28 days) | 0.848 | 1.197 | 2.48 | 16.7% |
| LightGBM, direct (lags 28+) | 0.841 | 1.223 | 2.57 | 11.5% |
| LightGBM, recursive | **0.820** | 1.235 | **2.38** | 12.2% |
| MLP | 0.857 | 1.193 | 2.43 | 17.3% |
| LSTM encoder-decoder | 0.844 | 1.191 | 2.53 | 14.8% |
| Temporal Fusion Transformer | 0.844 | **1.183** | 2.41 | 15.7% |

* Test window: Apr 25 to May 22, 2016 (d_1914 to d_1941). Validation: the 28 days before that. Training: everything before.
* 4,311 series (1,437 FOODS items x 3 Texas stores). 52% of test item-days are zero, which is why item-level MAPE can't be computed. MAPE is on the 9 store x department daily totals instead.
* WRMSSE is the official M5 metric (bottom level only here): each series' RMSE divided by its own one-day naive error, weighted by its dollar sales over the 28 days before the forecast.
* Why the neural nets lost: demand in the test month was 8.3% above the month before. MLP, LSTM and TFT predicted 12 to 13% below actual in total; recursive LightGBM was 6% above.
* Where the TFT won: on the 1,534 steady sellers its MAE was 2.02 vs 2.06 for LightGBM and the moving average.
* The TFT is my own PyTorch implementation of Lim et al. (2021): variable selection networks, gated residual networks, static covariate encoders, LSTM encoder-decoder, interpretable multi-head attention. 212K parameters, d_model 32, 4 heads, Tweedie loss (p = 1.5), Adam, lr 0.002, batch 256, early stopping on validation WRMSSE.
* LSTM: 2 layers, hidden 64, 148K parameters. MLP: 2 hidden layers of 256, 203K parameters.
