"""Adapter for the official AIC22 evaluator supplied separately with the dataset."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import numpy as np

COLUMNS = ['CameraId', 'Id', 'FrameId', 'X', 'Y', 'Width', 'Height', 'Xworld', 'Yworld']


def load_official(path):
    module = ast.parse(Path(path).read_text(encoding='utf-8-sig'), filename=str(path))
    modifications = []
    if not hasattr(np, 'asfarray'):
        def asfarray(value, dtype=np.float64):
            dtype = np.dtype(dtype)
            return np.asarray(value, dtype=dtype if np.issubdtype(dtype, np.inexact) else np.float64)
        np.asfarray = asfarray
        modifications.append('Process-local NumPy 2 asfarray compatibility for motmetrics; no metric change.')
    if importlib.util.find_spec('pytrec_eval') is None:
        imports = [n for n in module.body if isinstance(n, ast.Import)
                   and any(a.name == 'pytrec_eval' for a in n.names)]
        for node in imports:
            names = {a.asname or a.name for a in node.names if a.name == 'pytrec_eval'}
            if any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(module)):
                raise ImportError('Official evaluator uses pytrec_eval; install its dependency.')
            if len(node.names) != 1:
                raise RuntimeError('Unexpected combined import.')
            module.body.remove(node)
        modifications.append('Omitted unused pytrec_eval import; evaluator function bodies unchanged.')
    namespace = {'__name__': 'dataset_official_eval', '__file__': str(path)}
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace, modifications

import json


def official_filters(namespace, evaluator):
    """Expose original nested filters without changing their function bodies."""
    tree = ast.parse(Path(evaluator).read_text(encoding='utf-8-sig'))
    evaluate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'eval')
    names = ['removeOutliersROI', 'removeOutliersSingleCam', 'removeRepetition']
    body = [n for n in evaluate.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if len(body) != 3:
        raise ValueError('Unexpected official evaluator structure.')
    exposed = dict(namespace)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(evaluator), 'exec'), exposed)
    return exposed


def evaluate_official(namespace, truth, prediction, split, roidir, evaluator):
    try:
        frame = namespace['eval'](truth.copy(), prediction.copy(), dstype=split, roidir=str(roidir))
        return json.loads(frame.iloc[-1].to_json()), 'unmodified official eval function'
    except (ValueError, IndexError) as error:
        # Official code concatenates an empty list when no predictions survive.
        # Only extend this mathematically defined boundary, never swallow other errors.
        if str(error) != 'No objects to concatenate' and not prediction.empty:
            raise
        filters = official_filters(namespace, evaluator)
        filtered = prediction.copy()
        if not filtered.empty:
            filtered = filters['removeOutliersROI'](filtered, dstype=split, roidir=str(roidir))
            filtered = filters['removeOutliersSingleCam'](filtered)
            filtered = filters['removeRepetition'](filtered)
        if not filtered.empty or truth.empty:
            raise
        return {'idf1': 0.0, 'idp': None, 'idr': 0.0, 'idtp': 0,
                'idfp': 0, 'idfn': len(truth)}, 'empty-after-official-filters extension; undefined IDP is null'
