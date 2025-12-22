# logging_setup.py
import logging
from pythonjsonlogger import jsonlogger
from elasticsearch import Elasticsearch
import json

class ElasticsearchHandler(logging.Handler):
    def __init__(self, es_host="elasticsearch", es_port=9200, index="mlflow-metrics"):
        super().__init__()
        self.es = Elasticsearch([{"host": es_host, "port": es_port}])
        self.index = index

    def emit(self, record):
        log_entry = self.format(record)
        self.es.index(index=self.index, document=json.loads(log_entry))

def setup_logger(es_host="elasticsearch", es_port=9200, index="mlflow-metrics"):
    logger = logging.getLogger("mlops_logger")
    logger.setLevel(logging.INFO)

    # JSON formatter
    formatter = jsonlogger.JsonFormatter('%(asctime)s %(levelname)s %(message)s')

    # Console output
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Elasticsearch output
    es_handler = ElasticsearchHandler(es_host, es_port, index)
    es_handler.setFormatter(formatter)
    logger.addHandler(es_handler)

    return logger
