class VLLaMAError(Exception):
    pass

class ModelNotFoundError(VLLaMAError):
    pass

class InvalidModelError(VLLaMAError):
    pass

class OOMError(VLLaMAError):
    pass

class EmptyPromptError(VLLaMAError):
    pass

class ConfigError(VLLaMAError):
    pass

class InferenceError(VLLaMAError):
    pass

class ModelNotLoadedError(VLLaMAError):
    pass
