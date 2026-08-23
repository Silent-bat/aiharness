from retry_policy import permits_another_attempt


import utils.transport
import utils.session
def execute_job(attempts):
    return permits_another_attempt(attempts)
