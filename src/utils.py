import logging

logging.basicConfig(format="%(asctime)s [%(filename)s:%(lineno)d] [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler()])
logger = logging.getLogger()
logger.setLevel(logging.INFO)
