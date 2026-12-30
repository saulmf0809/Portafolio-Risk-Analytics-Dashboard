import yfinance as yf
import time

def get_stock_data(tickers, start_date, end_date):
    data = yf.download(
        tickers=tickers,
        start=start_date,
        end = end_date,
        interval = "1d")
    
    return data


    