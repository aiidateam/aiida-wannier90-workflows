"""Tests for the `Wannier90OptimizeWorkChain` class."""

from plumpy.process_states import ProcessState
import pytest

from aiida import orm
from aiida.common import LinkType


@pytest.mark.parametrize("spin", ("up", "down"))
def test_prepare_wannier90_plot_inputs_spin_collinear(
    generate_workchain,
    generate_inputs_wannier90,
    fixture_localhost,
    generate_calc_job_node,
    generate_remote_data,
    spin,
):  # pylint: disable=redefined-outer-name,too-many-arguments
    """Test the plot inputs of each collinear spin channel without the optimize loop.

    The plot run must restart from the wannier90 run of the same spin channel and
    symlink the UNK files of the pw2wannier90 run of that channel.
    """
    inputs = generate_inputs_wannier90()
    inputs["optimize_disproj"] = orm.Bool(False)
    inputs["separate_plotting"] = orm.Bool(True)
    workchain = generate_workchain("wannier90_workflows.optimize", inputs)
    assert workchain.setup() is None
    workchain.ctx.spin_collinear = True
    workchain.ctx.current_spin = spin

    def generate_workflow_with_calc(parameters):
        workflow = orm.WorkflowNode()
        workflow.store()
        calcjob = generate_calc_job_node(
            "wannier90.wannier90",
            fixture_localhost,
            inputs={
                "parameters": orm.Dict(parameters),
                "settings": orm.Dict({"postproc_setup": False}),
            },
            store=False,
        )
        calcjob.set_process_state(ProcessState.FINISHED)
        calcjob.set_exit_status(0)
        calcjob.base.links.add_incoming(
            workflow, link_type=LinkType.CALL_CALC, link_label="iteration_01"
        )
        calcjob.store()
        return workflow

    workchain.ctx[f"workchain_wannier90_pp_{spin}"] = generate_workflow_with_calc(
        {"num_wann": 4}
    )
    for channel in ("up", "down"):
        workchain.ctx[f"workchain_wannier90_{channel}"] = generate_workflow_with_calc(
            {"num_wann": 4, "spin": channel}
        )

    current_folder = generate_remote_data(
        computer=fixture_localhost, remote_path=f"/path/wannier90_{spin}"
    )
    workchain.ctx[f"current_folder_{spin}"] = current_folder

    pw2wannier90 = orm.WorkflowNode()
    pw2wannier90.store()
    remote = generate_remote_data(
        computer=fixture_localhost, remote_path=f"/path/pw2wannier90_{spin}"
    )
    remote.store()
    remote.base.links.add_incoming(
        pw2wannier90, link_type=LinkType.RETURN, link_label="remote_folder"
    )
    workchain.ctx[f"workchain_pw2wannier90_{spin}"] = pw2wannier90

    inputs = workchain.prepare_wannier90_plot_inputs()["wannier90"]

    assert inputs["remote_input_folder"] == current_folder
    assert inputs["parameters"]["spin"] == spin
    assert inputs["parameters"]["restart"] == "plot"
    assert (
        fixture_localhost.uuid,
        f"/path/pw2wannier90_{spin}/UNK*",
        ".",
    ) in [tuple(_) for _ in inputs["settings"]["additional_remote_symlink_list"]]
