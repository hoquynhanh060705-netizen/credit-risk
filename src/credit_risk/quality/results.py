from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class QualityResult:
    check_id: str
    scope: str
    status: str
    observed: Any
    expected: Any
    violations: int
    message: str

    def __post_init__(self):
        if self.status not in {'PASS', 'WARNING', 'FAIL'}:
            raise ValueError('Unsupported quality status: ' + self.status)

    def to_dict(self):
        return asdict(self)


class QualityError(ValueError):
    def __init__(self, result: QualityResult):
        self.result = result
        super().__init__(f'{result.check_id} [{result.scope}]: {result.message}; observed={result.observed}')


def require(result: QualityResult) -> QualityResult:
    if result.status == 'FAIL':
        raise QualityError(result)
    return result


def result(check_id, scope, observed, expected, violations, message, warning=False):
    return QualityResult(check_id, scope, ('WARNING' if warning else 'FAIL') if violations else 'PASS',
                         observed, expected, int(violations), message)
