import flwr as fl
from flower_fl.common import split_bank_data, init_model

X, y = split_bank_data()[0]  # ICICI

model = init_model(X, y)

class Client(fl.client.NumPyClient):
    def get_parameters(self, config):
        return [model.coef_, model.intercept_]

    def set_parameters(self, parameters):
        model.coef_ = parameters[0]
        model.intercept_ = parameters[1]

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        new_model = init_model(X, y)
        model.coef_ = new_model.coef_
        model.intercept_ = new_model.intercept_
        return self.get_parameters(config), len(X), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        return 0.0, len(X), {}

fl.client.start_numpy_client(server_address="localhost:8080", client=Client())