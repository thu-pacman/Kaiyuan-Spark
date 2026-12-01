import importlib

class NodeRegistry(dict):
    def __missing__(self, name):
        # Import only the requested node and its actual dependencies.
        import datafiner
        try:
            getattr(datafiner, name)
        except AttributeError as exc:
            raise KeyError(name) from exc
        if name not in self:
            raise KeyError(name)
        return self[name]


CLASS_REGISTRY = NodeRegistry()


def register(name, required_packages=None):
    def decorator(cls):
        if required_packages is not None:
            for pkg in required_packages:
                try:
                    importlib.import_module(pkg)
                except ImportError:
                    print(f"[register] {name} skipped: requires '{pkg}' not installed.")
                    return cls
        CLASS_REGISTRY[name] = cls
        return cls

    return decorator
