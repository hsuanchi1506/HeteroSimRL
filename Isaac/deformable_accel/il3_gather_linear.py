"""Generated 2026-10-28 by il3_profile tooling from newton 1.6.1 newton/_src/solvers/vbd/particle_vbd_kernels.py:
gather_particle_body_contact_force_and_hessian with the O(k^2) ordered selection replaced by a single walk of the
contact linked list. Used by il3_fast_contacts.py (IL3_GATHER_LINEAR=1)."""

import warp as wp

from newton._src.solvers.vbd import particle_vbd_kernels as _pk

globals().update({_k: _v for _k, _v in vars(_pk).items() if not _k.startswith("__")})


@wp.kernel
def gather_particle_body_contact_force_and_hessian_linear(
    # inputs
    dt: float,
    particle_ids_in_color: wp.array[wp.int32],
    pos_anchor: wp.array[wp.vec3],
    pos: wp.array[wp.vec3],
    # body-particle contact
    friction_epsilon: float,
    particle_radius: wp.array[float],
    body_particle_contact_indices: wp.array[wp.vec3i],
    particle_contact_head: wp.array[int],
    particle_contact_next: wp.array[int],
    # per-contact soft AVBD parameters for body-particle contacts (shared with rigid side)
    body_particle_contact_penalty_k: wp.array[float],
    body_particle_contact_material_kd: wp.array[float],
    body_particle_contact_material_mu: wp.array[float],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_q_prev: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    contact_shape: wp.array[int],
    contact_body_pos: wp.array[wp.vec3],
    contact_body_vel: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    shape_margin: wp.array[float],
    contact_barycentric: wp.array[wp.vec3],
    # outputs
    particle_forces: wp.array[wp.vec3],
    particle_hessians: wp.array[wp.mat33],
):
    """Same as Newton's gather_particle_body_contact_force_and_hessian, but walks the particle's contact list once
    in list order (O(k) link reads) instead of picking the smallest unconsumed node each time (O(k^2)). The
    summation order follows the list, so results can differ from the original in the last bits."""
    particle_index = particle_ids_in_color[wp.tid()]
    force = wp.vec3(0.0)
    hessian = wp.mat33(0.0)
    head = particle_contact_head[particle_index]

    node = head
    while node >= 0:
        contact_index = node // 3
        corner = node - 3 * contact_index
        corners = body_particle_contact_indices[contact_index]
        contact_ke = body_particle_contact_penalty_k[contact_index]
        contact_kd = body_particle_contact_material_kd[contact_index]
        contact_mu = body_particle_contact_material_mu[contact_index]

        if corners[1] < 0:
            contact_force, contact_hessian = _eval_body_particle_contact(
                particle_index,
                pos[particle_index],
                pos_anchor[particle_index],
                contact_index,
                contact_ke,
                contact_kd,
                contact_mu,
                friction_epsilon,
                particle_radius,
                shape_body,
                body_q,
                body_q_prev,
                body_qd,
                body_com,
                contact_shape,
                contact_body_pos,
                contact_body_vel,
                contact_normal,
                shape_margin,
                dt,
            )
            force += contact_force
            hessian += contact_hessian
        else:
            bary = contact_barycentric[contact_index]
            contact_force, contact_hessian, _cp_world = _eval_soft_ef_contact(
                contact_index,
                corners,
                bary,
                pos,
                pos_anchor,
                particle_radius,
                contact_ke,
                contact_kd,
                contact_mu,
                friction_epsilon,
                shape_body,
                body_q,
                body_q_prev,
                body_qd,
                body_com,
                contact_shape,
                contact_body_pos,
                contact_body_vel,
                contact_normal,
                shape_margin,
                dt,
            )
            weight = bary[corner]
            force += weight * contact_force
            hessian += (weight * weight) * contact_hessian
        node = particle_contact_next[node]

    # Plain write, no atomics: later spring/self-contact kernels accumulate on top.
    particle_forces[particle_index] = force
    particle_hessians[particle_index] = hessian


