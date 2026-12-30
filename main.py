from data_loader import  get_stock_data
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np 
from data_loader import  get_stock_data
from maths import simple_returns,log_returns
tickers = ["AAPL", "MSFT", "NVDA"]

start_date = "2025-01-01"
end_date = "2026-12-10"

data = get_stock_data(tickers,start_date,end_date)

prices = data["Close"]

print(prices)
prices.plot()

# simple_returns
s_returns = simple_returns(prices)

s_returns.plot()
plt.title("Daily Stock Returns")
plt.xlabel("Date")
plt.ylabel("Returns")


#log returns
l_returns = log_returns(prices)
l_returns.plot()
plt.title("Daily Stock Returns")
plt.xlabel("Date")
plt.ylabel("Returns")


s_returns["NVDA"].plot(label="Simple Returns")
l_returns["NVDA"].plot(label="Log Returns")

plt.title("NVDA Returns Comparison")
plt.legend()
plt.axhline(0, color="black")



print(s_returns.head())
print(l_returns.head())
plt.show()
