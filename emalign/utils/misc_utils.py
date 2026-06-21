import os
import time
import datetime


### Get timestamp
def get_timestamp():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), time.perf_counter()


### Return absolute path
def abspath(path):
    return os.path.abspath(os.path.expanduser(path))


### Join path
def pjoin(*p):
    return os.path.join(*p)
