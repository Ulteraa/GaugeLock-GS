from runtime_config import environment_config, format_scene_text
_config=environment_config('dtu')
globals().update(_config)
def scene_text(value): return format_scene_text(value,_config)
