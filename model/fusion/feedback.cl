// Each work-group owns one episode. A lane owns one coordinate of the
// guide or the current support. All lanes participate in every barrier.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void feedback(
    __global const int *offsets, __global const int *widths,
    __global const double *rows, __global const uchar *flags,
    __global const double *maps, int branches, int stride, int rounds, int persistent,
    __local double *state, __local double *response, __global double *history)
{
    const int lane = get_local_id(0);
    const int episode = get_group_id(0);
    const int dim = widths[0];
    int started = 0;
    state[lane] = 0.0;
    for (int t = offsets[episode]; t < offsets[episode + 1]; ++t) {
        __global const double *row = rows + (size_t)t * stride;
        // Presence by branch, fresh guide, any fresh observation.
        __global const uchar *seen = flags + (size_t)t * (branches + 2);
        if (seen[0] && seen[branches + 1]) {
            if (lane < dim) {
                if (!started || !persistent)
                    state[lane] = tanh(row[lane]);
                else if (seen[branches])
                    state[lane] = (state[lane] + tanh(row[lane])) * 0.5;
            }
            started = 1;
            for (int r = 0; r < rounds; ++r) {
                barrier(CLK_LOCAL_MEM_FENCE);
                double change = 0.0;
                int active = 0;
                int base = dim;
                for (int b = 1; b < branches; ++b) {
                    const int width = widths[b];
                    if (seen[b]) {
                        __global const double *a = maps + (size_t)(base - dim) * dim;
                        if (lane < width) {
                            double dot = 0.0;
                            for (int j = 0; j < dim; ++j)
                                dot += state[j] * a[lane * dim + j];
                            response[lane] = tanh(row[base + lane] * (1.0 + dot));
                        }
                        barrier(CLK_LOCAL_MEM_FENCE);
                        if (lane < dim) {
                            double dot = 0.0;
                            for (int j = 0; j < width; ++j)
                                dot += response[j] * a[j * dim + lane];
                            double proposal = tanh(dot);
                            double gate = 0.5 * (1.0 + tanh(state[lane] * proposal));
                            change += gate * (proposal - state[lane]);
                        }
                        // Finish reading this response before reusing scratch space.
                        barrier(CLK_LOCAL_MEM_FENCE);
                        ++active;
                    }
                    base += width;
                }
                // All proposals used the same state. Commit exactly once.
                if (lane < dim && active)
                    state[lane] += change / active;
            }
        }
        if (lane < dim)
            history[(size_t)t * dim + lane] = state[lane];
    }
}
