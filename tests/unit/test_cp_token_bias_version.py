"""Only the frozen upstream and byte-identical curated operator APIs are admitted."""
import pytest

from opendde_kernel.integrations._capacity.v040_cp_diffusion_bias_rows import require_bioir_operator_api


@pytest.mark.parametrize('version', ['0.2.1', '0.2.1+opendde1', '0.2.1+openddecu12', '0.2.1+openddecu13'])
def test_known_operator_payload_version(version):
    require_bioir_operator_api(version)


@pytest.mark.parametrize('version', ['0.1.0', '0.2.0', '0.2.2', '0.3.0', '0.2.1+unknown'])
def test_unknown_operator_api_is_not_silently_admitted(version):
    with pytest.raises(ValueError, match='unreviewed'):
        require_bioir_operator_api(version)
