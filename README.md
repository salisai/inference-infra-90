# Inference Engineering

A hands-on, build-in-public journey through LLM inference and infrastructure: from how a single token is generated, to GPU kernels, to serving models at scale in production.

**Note**: I'm writing it for my own revision and documentation purpose. Corrections and issues are welcome.

We will cover in the following order: 
1. GPUs and Kernel Foundations 
2. Transformer Inference Mechanics 
3. Serving Engine Internals 
4. Optimizations 
5. Multi-GPU and Large-Scale Serving 
6. Production Infrastructure 

<br/>

# GPUs and Kernel Foundations  


## Day 1: GPU Arachitecture For Inference Engineers 

### Why We Moved from CPUs to GPUs

Until ~2004, extra transistors were used to push clock speeds higher, which made single cores faster. But power rises roughly with the cube of frequency, and chips hit a ~100W power and cooling wall, so clocks stalled while transistor counts kept growing.

![48 Years of Microprocessor Trend Data](./assets/day1/MicroprocessorsTrend.png)

*Source: [Source of the Image](https://enccs.github.io/openmp-gpu/gpu-architecture/)*



The industry pivoted from "one faster core" to "many cores," which only helps when work can be parallelized. GPUs, built for massively parallel graphics, take this idea to the extreme: thousands of simple cores instead of a few complex ones. With CUDA (2006), GPUs became programmable for general computing, and since deep learning is mostly parallel matrix math, they became the default hardware for AI.

### CPUs vs GPUs 
![GPUs vs CPUs](./assets/day1/GPUvsCPU.png)

<br/>
CPUs optimize for fast execution of a few threads using big caches, while GPUs optimize for throughput across thousands of threads, spending transistors on computation and hiding memory latency with parallelism.

Most of the transistors in CPUs go to the cache and control units. In GPUs more focus is on processing cores. 

![GPUs vs CPUs](./assets/day1/GPUvsCPU2.png)

### Hardware Side 
**Note**: We will mostly focus on NVIDIA Volta GV100 Architecture
![GPUs vs CPUs](./assets/day1/insideGPU.png)


**PCIe 3.0 Host Interface**: the link between the GPU(device) and the host machine(CPU). Data and command enter here. 


**Giga Thread Engine**: The global schedular. It receives work from the host and hands thread blocks out to the SMs. 


Inside GPU, there are many **GPC(Graphics Processing Cluster)**, which work like a mini-GPU. Here are 6 GPCs. Inside each each GPC there are many **TPC(Texture Processing Cluster)**. Each GPC has 7 TPCs. Each TPC contains 2 SMs (one on top, one on the bottom). 


**Streaming Multiprocessors(SMs)** are the real workhorse.Each SM in Volta GV100 is divided into 4 processing blocks. There are 84 SMs inside GV100. NVIDIA disable 4 of them, which improves manufacturing yeild. Inside each SM there are: 
- CUDA cores(64 per SM). Executes FP32.
- INT cores(64 per SM)
- FP64 cores(32 per SM): used heavily in scientific computing and HPC. 
- Tensor cores(8 per SM): do fast mma(matrix multliply-accumulate)
- Warp schedulars and dispatch units: pick which group of 32 threads(which they called a warp) runs next. 
- Register file: very fast per-thread storage. Total of 256KB for all the four blocks of SM combinely(64KB x 4 blocks)
- Shared memory/L2 cache: fast on-chip memory that threads in a block(group of threads) share. It provides 128 KB storage. 
- Load/Store units and special function units(SFUs)(4 per SM): memory access and opeartions like exp, sin, rsqrt etc. 

![GPUs vs CPUs](./assets/day1/SM.png)


**L2 Cache**: one large cache shared by all SMs. It sits between the compute units and main memory, so data reuse across SMs avoids trips to HBM. It provides 6MB of storage capacity. 

**Memory controllers**: they move data between the L2/SMs and the HBM2 memory. 

**HBM2**: the GPU's main high-bandwidth memory, which holds model weights and the KV cache. There are in total 4 stacks of HBM2 delivering 900GB/s of bandwidth. It provides 16 or 32 GB of VRAM. H100 use HBM3. 

**High-speed hub + NVLink**: the hub connects the chip to 6 NVLink ports, whch provide fast GPU-to-GPU communication, must faster than PCIe(Peripheral Component Interconnect Express). This is what multi-GPU tensor parallelism relies on.
 
Outside the SMs, a GPC also shares things like the raster engine(graphics) and connects to the L2 cache and HBM/GDDR memory at the chip level. 


### Software Side: thread > block > grid 
- **Thread**: one copy of your kernel code, with its own registers and its own ID. 
- **Thread block**: a group of threads(up to 1024). guarantees: run on one SM, all threads at the same time, can share shared memory, can sync with `__syncthreads()`. 
- **Grid**: all blocks of one kernel launch. 
- **Thread block cluster**: a group of blocks placed on the same GPC. They can use other's shared memory(distributed shared memory). 



#### Warps: 
- the hardware split every block into warps of 32 consecutive threads. The warp size is fixed. 
- Block of 256 threads = 8 warps. 
- Block of 100 threads = 4 warps. The last warp has only 4 real threads, the other 28 slots are wasted. Use block sizes that are multiples of 32. 

![Software and hardware](./assets/day1/softwareAndHardware.png)

![Software and hardware](./assets/day1/threadblocks.png)

All 32 threads of a warp run the same instruction at the same time, each on its own data. Its called SIMT(Single Instruction, Multiple Threads). You write normal scalar code like `a[i] + b[i]`. The hardware groups threads into warps for you. With CPU SIMD ou must write vector code yourself. 

One control unit serves 32 cores, so the chip spends less area on control and more on compute. 

### Memory Hierarchy 
![Memory Hierarchy of GPUs](./assets/day1/MemHierarchy.png)

Each level closer to SM is faster and smaller. Moving data costs time and energy. Register access costs at least 10x less energy than global memory access, and needs fewer instructions. 

### On Chip and Outer Chip Interconnects
Inside the GPU, SMs reach memory through a crossbar to the L2 cache slices, which connect to memory controllers and HBM stacks. This spreads traffic over many channels and gives 3.35 TB/s on H100 SXM. Many SMs hitting the same L2 slice compete at the crossbar, so access patterns matter.

![On chip interconnect](./assets/day1/onchip-interconnect.png)

Inside a DGX H100 node, 8 GPUs connect through NVSwitch using NVLink 4.0, with 900 GB/s per GPU (total, both directions). Any GPU can reach any other at full speed, so tensor parallelism stays inside a node. PCIe Gen5 (about 128 GB/s) connects the GPUs to the host CPUs and NICs, not GPU to GPU.


![Outer chip interconnect](./assets/day1/OuterChip.png)


![Cluster](./assets/day1/Cluster.png)


For more indepth dive: 
- [Model GPU Glossary][https://modal.com/gpu-glossary]
- First few chapters of the book, Programming Massively Parllallel Processors 
- [H100 GPU Architecture][https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/]

<br/>

## Day 2: CUDA Basics 
Before 2006, GPUs were used mostly for graphics and gamings. Some researchers used graphics shader langauges for general math, but they had to rewrite their problem as a graphics problem. It was hard. In 2006, NVIDIA introduced CUDA (Compute Unified Device Architecture) with the G80 GPU. The first public release came in 2007. CUDA lets you write GPU programs in C/C++. 

There are also other options like OpenCL, AMD ROCm/HIP, Triton etc, but today most AI software runs on CUDA. PyTorch calls CUDA kernels underneath. 

### Data Parallelism 
GPUs are massively parallel data processors. The same operation is applied to many pieces of data, and each piece is independent. 

**For example**: converting a pixel to gray (`L = 0.299r + 0.587g + 0.114b`, one pixel doesn't need other pixels), adding two vectors, one output element of a matrix multiply. 

GPUs are built for data parallelism. CUDA is the way to express it. 


### Host and Device 
- Host: CPU and system RAM. 
- Device: GPU and its own memory(HBM/GDDR).
- Kernel: a function that runs on the device, many times in parallel. 
- A CUDA program is normal C++ with some device code added. Host code runs first, serially. When it calls a kernel, the GPU starts many threads. All threads of one launch form a grid. 
- All threads run the same code, and each uses its own index to choose its data. This is called SPMD(Single Program, Multiple Data). 
- A kernel launch is asynchronuous the host continuous right after the launch and does not wait. 


![CUDA programming running](./assets/day2/cudaScheme.png)

### Some Common Keywords 
![CUDA keywords](./assets/day2/keywords.png)

### Thread, Blocks and Global Index 
- A grid is an array of blocks. Each block is an array of threads. All blocks have the same size, up to 1024 threads per block. 
- There are some built-in variables inside a kernel: 
 - `threadIdx.x`: thread number inside its block(starts at 0). 
 - `blockIdx.x`: block number inside a grid. 
 - `blockDim.x`: threads per block. 
- Blocks and threads can also be 2D or 3D (add `threadIdx.y, blockIdx.y, blockDim.y` for 2D. Similarly .z for 3D.). For vectors, 1D is enough. 

In CUDA, x is the horizontal direction (columns), and y is the vertical direction (rows). Unlike a math graph, y increases downward: row 0 is at the top. Counting starts at 0, so thread (1,2) means column 1, row 2.

![Thread Ordering Inside a Grid and Blocks](./assets/day2/grid.png)

- For the highlighted thread: `col = 2 * 4 + 1 = 9`, `row = 1 * 4 + 2 = 6`. It handles position (9, 6) in a 12 x 8 area.
- In a row-major matrix, this position is the element at `row * width + col`:


Global index of thread will: 
```cpp
int x = blockIdx.x * blockDim.x + threadIdx.x;
int y = blockIdx.y * blockDim.y + threadIdx.y; 
```


This variable `x` is private to each thread (it lives in a register). The loop of the CPU version disappears: each thread is one loop iteration. 

#### Boundary Check and number of blocks 
```cpp
if (row < height && col < width) {
    C[row * width + col] = A[row * width + col] + B[row * width + col];
}
```

The `if` is the 2D boundary check. It is needed when the matrix size is not a multiple of the block size.

#### How the GPU manages the grid 
- **Blocks go to SMs.** Each of the 6 blocks is given to an SM. An SM can hold several blocks, and blocks can run in any order. All threads of one block stay on the same SM.
- **Blocks are split into warps.** The hardware flattens the 2D block into one line of thread numbers(remember, warps are formed inside blocks, not across grid), with x changing fastest, then y using: 

```
linear id = threadIdx.y * blockDim.x + threadIdx.x
```

Then every 32 consecutive threads of the block form one warp. 0 to 31 form the first, 32 to 63 the second one and so on. 

The block has 4 x 4 = 16 threads. Thread (1,2) has linear id `2 * 4 + 1 = 9`, so it is in warp 0, lane 9. 16 threads is less than one warp (32), so **16 lanes of that warp are empty and wasted**. Resources are underutilized here, which is the best way to do it. The small block is only for drawing.

![Warps ordering](./assets/day2/warps.png)
So here there are 6 warps. 

- **In real code:** use block sizes that are a multiple of 32, for example 16 x 16 = 256 threads = 8 warps. In a 16 x 16 block, warp 0 covers rows 0 and 1, warp 1 covers rows 2 and 3, and so on.

- **Why x changes fastest:** the 32 threads of a warp then have consecutive `col` values. They read consecutive addresses in a row-major matrix, and the hardware can merge these reads into few memory transactions (coalescing).


### Vector Addition Kernel Code 
Will end the day with understanding and coding of vector additional kernel. Vectors are 1 dimension array or list. So we will start with this: 

```cpp
__global__ void vecAddKernel(const float* A, const float* B, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}
```

- `__global__`: it runs on the CPU, launched from the CPU
- `A, B, C`: GPU addresses of the arrays. C is the array in which we will store the output. `n` is the size. 
- `i` is the thread's own element number. 
- `if(i < n)`: skip extra threads that have no elements. Each thread does one addition for now. 

Now to run this from the host side we use write some code: 
```cpp
float *A_d, *B_d, *C_d;
size_t size = n * sizeof(float);

cudaMalloc((void**)&A_d, size);//allocate on GPU
cudaMalloc((void**)&B_d, size);
cudaMalloc((void**)&C_d, size);

cudaMemcpy(A_d, A_h, size, cudaMemcpyHostToDevice);//CPU->GPU
cudaMemcpy(B_d, B_h, size, cudaMemcpyHostToDevice);

vecAddKernel<<<blocks, threads>>>(A_d, B_d, C_d, n); //run on GPU
cudaMemcpy(C_h, C_d, size, cudaMemcpyDeviceToHost); //GPU->CPU

cudaFree(A_d); cudaFree(B_d); cudaFree(C_d); //free GPU space
```

- `cudaMalloc`: allocates GPU memory and stores the address in A_d.
- `cudaMemcpy(dst, src, bytes, direction)`: copies data between CPU and GPU.
- `<<<blocks, threads>>>`: how many blocks, and how many threads per block.
- `blocks = (n + threads - 1) / threads`: n divided by threads, rounded up.
- `cudaFree`: gives the GPU memory back.

Today we covered the fundamental model of CUDA, how threads, blocks, grid, warp work. Tomorrow we will move toward naive version of matrix multiplication and more indepth of 2d grids. 


## Day 3: Matrix Multiplication 
A 2D matrix is stored as a 1D array. C, C++ and CUDA use row-major order: the elements of row 0 first, then row 1, and so on. Opposite to this we have column-major order, first the first column, then second and so on. Fortran, MATLAB, R, Pandas, OpenGL use column-by-column in contiguous memory. 


![Row Major Order](./assets/day3/row-major.png)

For 3D: we have `index = plane * (Width * Height) + row * Width + col`

Now we will come towards matmul. In matmul we get one element in the output matrix from the dot product of one matrix row and second matrix column. For example: 

![Row Major Order](./assets/day3/matmul.png)

### Naive matmul kernel 
```cpp
// M, N are the input matrices and P is the output
__global__ void MatrixMulKernel(const float* M, const float* N, float* P, int Width){
    int row = blockIdx.y * blockDim.y + threadIdx.y; 
    int col = blockIdx.x * blockDim.x + threadIdx.x; 

    if (row < Width && col < Width){ //boundary check for square matrix
        float Pvalue = 0.0f; 
        for (int k = 0; k < Width; ++k){
            Pvalue += M[row * Width + k] * N[k * Width + col];
        }

        P[row * Width + col] = Pvalue; //one write
    }
}
```

- `row * Width`: jumps to the start of the row, and `+k` steps right inside that row as k grows. 
- If you look, the movement is different in second matrix. `col` selects the column and `k + Width` jumps down one whole row per step of k. 



### Global memory reads and writes (naive kernel)

W = Width (matrices are W x W). Counts are in elements (1 float = 4 bytes).

| | Per thread (one output) | Whole kernel |
|---|---:|---:|
| Reads from M | W | W x W x W = W³ |
| Reads from N | W | W³ |
| **Total reads** | **2W** | **2 x W³** |
| **Writes to P** | **1** | **W²** |
| FLOPs | 2W | 2 x W³ |

Example with W = 4: 16 threads x 8 reads = **128 reads**, **16 writes**.

<br/>

### Bigger sizes

| W | Global reads | Reads in bytes | Writes | Minimum possible reads (each element once) |
|---:|---:|---:|---:|---:|
| 4 | 128 | 512 B | 16 | 32 |
| 1024 | 2,147,483,648 | 8.6 GB | 1,048,576 | 2,097,152 |
| 2048 | 17,179,869,184 | 68.7 GB | 4,194,304 | 8,388,608 |

<br/>
Every element of M and N is read W times, once for each output that needs it. This repeated reading is the waste, which tiling solved(coming topic). 

- Arithmatic intensity (no cache): 2W³ FLOPs/(2W³ x 4 bytes) = 0.25 FLOP per byte. 
- The H100 needs about 300 FLOPs per byte to be compute-bound. The naive kernel is far on the memory-bound side. 


## Day 4: Memory access: Coalescing 
The goal for today is to see with measurements that the way threads touch memory can change speed by 4x to 8x. We use simple copy kernels.

- Global memory is DRAM(HBM or GDDR). Reading one cell is slow. To compensate, DRAM returns a burst: a block of consecutive bytes for each access. Bytes of the burst that you use are cheap. Bytes you don't use are wasted. 

- The GPU caches work the same way. Data moves in cache lines of 128 bytes and each line has four 32-byte sectors. A memory transaction fetche whole sectors. 

- So the speed depends on how many sectors a warp must fetch, not on how many bytes it needs. 

![Efficient Memory Fetching](./assets/day4/sectors.png)

There are three types of global memory access: 

1. **Contiguous access(Coalesced)**: consecutive threads access consecutive memory locations. The GPU combines these reqeusts into fewer memory transactions. 

2. **Stried Access(Uncoalesced)**: consecutive threads access memory locations separated by a fixed distance(stride). This requires more memory transactions and wastes bandwidth. 

3. **Random access(scattered):** threads access unrelated memory locaitons with no predictable pattern. The GPU may need separate memory transactions for each access, resulting in poort memory efficieny. 


### Coalescing

A warp has 32 threads, and they all load at the same moment. The hardware checks which sectors these 32 loads need.

- **Coalesced:** the 32 threads read 32 neighbouring floats. They need 128 bytes in total, which is 4 sectors. All the fetched data is used.

- **Not coalesced:** the threads read floats that are far apart. Each thread needs a different sector. For example, the GPU fetches 32 sectors (1024 bytes) to use 128 bytes(useful bytes/fetched bytes = 128/1024 = 12.5%). **The other 87.5% of the fetched data is wasted.** 

Fewer sectors per warp = faster load.

### How the stride changes it

Stride = how many floats apart neighbouring threads read. Thread t reads element `t * stride`.

| Stride | Sectors fetched per warp | bytes spanned by the warp | Useful data |
|---:|---:|---:| ------:|
| 1 (best) | 4 | 128 | 128/ 128 = 100% |
| 2 | 8 | 256 | 128/256 = 50% |
| 4 | 16 | 512 | 128/512 = 25% |
| 8 or more | 32 | 1024 | 128/1024 = 12.5% |

![Efficient Memory Fetching](./assets/day4/coalescing.png)


From stride 8, every thread already uses its own sector (32 threads = 32 sectors). So it cannot get worse than 12.5%.

<br/>

If the 32 floats start in the middle of a sector, the warp touches 5 sectors instead of 4. This is 80%(128/160) useful. The effect is small on modern GPUs, because the cache keeps the neighbouring sector for the next warp.

![Misaligned access](./assets/day4/misaligned.png)


Writes follow the same rule. A store that changes only part of a sector can be even worse than a load. With ECC on, the GPU must read the sector, change it, and write it back.


The rule is to make `threadIdx.x` move along the contiguous index, so that neighbouring threads access neighbouring floats.


### How to Get Coalesced Memory Access 
The rule is to map consecutive threads to consecutive memory locations. 

- The threads of a warp have consecutive `threadIdx.x`. So `threadIdx.x` must move along the contiguous index of the array. 

- Row-major matrix: element (row, col) is at `row * Width + col`. The column is contiguous so col must come from threadIdx.x. Moving across columns increases the memory index by one. 

- `N[k * Width + col]` is coalesced. `M[row * Width + k]` has the same address for all threads of a warp. (one value from the M is broadcasted). 

- If threads walk down a column (`A[col * Width + row]`), their addresses are `Width` apart. Uncoalesced. 

- Use structure of arrays (one array per field) instead of array of structures when each thread reads the same field of different items. 

### Shared Memory 
Shared memory has 32 banks, each 4 bytes wide. Word number i is in bank i % 32. If the 32 threads of a warp use 32 different banks, all are served in one step. If several threads use different addresses in the same bank, that is a bank conflict. The accesses are served serially: one after another. If several threads read the same address, it is a braodcast. No conflict, like in the third point in the previous section. 

Tomorrow we will cover some more memory optimizations. 

## Day 5: More on GPU Memory  
### Occupancy
Registers are very small, extremely fast storage locations physically located inside the SM's execution hardware.

![Grid diagram](./assets/day5/grid.png)

Each thread has its own logical register values. Other threads can't directly access that thread's registers. Registers hold intermediate values, pointers, loop counters and calculations. The compiler decides how many registers a thread needs. 

An SM has a finite register file. If too many registers are required by simultaniously resident threads, fewer threads can reside on that SM. 

- **Active warps per SM** = active thread blocks per SM * active warps per block
- **Active threads per SM** = active thread blocks per SM * ThreadsPerBlock 

- **Active thread blocks per SM** = Min(warp-based-limit, registers-based limit, shared-memory-based-limit)


![Grid diagram](./assets/day5/formula.png)

What happens while the warp waits for data? The SM schedular can select another eligible warp and execute its instructions. This is called latency hiding. 

The purpose of occupancy is to provide enough resident warps to help hide execution latency.

**A kernel with 50% occupancy can outperform a kernel with 100% occupancy if it has better instruction-level parallelism, less redundant work, or better memory behavior.**

### Register Pressure 
Describes the demand placed on the available register resources by a kernel's live values. 

If many values must remain alive at the same time, the compiler needs more registers per thread. That increases register pressure. 

More resources consumed per thread can reduce the number of resident threads and warps.

### Register Spilling 
Imagine the compiler wants to keep 100 values available for a thread, but the compiler or hardware allocation constraints make it unable to keep all those values in registers.

It may place some values in local memory. This is called register spilling. register spilling can cause additional memory traffic and reduce performance.


## Day 6: Memory Optimizations 
### Vectorized Memory Access 
We have studied that coalescing groups memory requests from multiple threads into one big transaction. **Vectorization** lets a single thread load or store multiple consecutive values in one wide operation. 

**How cuda implements it**: 
- a standard float is 32 bits(4 bytes). 
- a float4 is a built-in CUDA type holding four consecutive float values: 128 bits (16 bytes). 
- Instead of executing four separate 32-bit load instructions, the compiler generates one 128-bit load instruction. 

![Vectorized Load/Store](./assets/day6/vectorized-loadstore.png)

**Why it improves performance**: 
1. Fewer Instructions: Cuts memory load/store instructions by up to 4x, freeing up the GPU's instruction scheduler.

2. Lower Address Overhead: The GPU calculates one base memory address instead of four separate addresses

3. Better Bandwidth Utilization: Moves larger chunks of data per clock cycle from Global Memory to registers.


### Thread Coarsening 
Each thread processes multiple data elements sequentially instead of a strict 1-to-1 mapping between threads and data elements. Instead of launching 1024 threads for 1024 elements (where thread `i` handles element `i`), you launch fewer threads (eg. 256) and have each thread run a small loop to process multiple elements (eg. 4 elements each). 

**Standard 1:1 Mapping**: 

```
int i = blockIdx.x * blockDim.x + threadIdx.x;
B[i] = A[i] * 2;
```

![Thread Coarsening](./assets/day6/thread-coarsening.png)

**Coarsed Mapping**: 
```cpp 
int tid = blockIdx.x * blockDim.x + threadIdx.x;
int unroll_factor = 4;
int start_idx = tid * unroll_factor;

#pragma unroll
for (int j = 0; j < unroll_factor; j++) {
    B[start_idx + j] = A[start_idx + j] * 2;
}
```

**Why it improve performance**: 
1. Reduced Thread Overhead: Cuts down the total number of threads managed by the GPU schedular, lowering control flow and indexing overhead. 

2. Increased instruction-level parallelism(ILP): By loading multiple values inside the same thread, the compiler can overlap independent instructions and hide execution latency. 

3. If the same element or neighboring elements are accessed mutliple times within the thread's local loop, they can stay in fast registers instead of being refetched from memory. 

**But there is a tradeoff**: 
Because a single threads handles multiple elements simulteneously. It needs more registers to store those intermediate values. If register usage exceeds the hardware limit, the GPU resorts to register spilling (writing data to slow local memory), which can severly hurt performance and reduce active warp occupancy. 



### Day 7: Tiled Matrix Multiplication 
In day 3, we saw that naive matmul is severely memory-bound. Every element of the M and N matrces is read W times from slow HBM, giving an arithmatic intensity of just 0.25 FLOP/byte. 

The core idea of tiling is, instead of computing an entire dot product directly from **global memory**, we break the matrices into smaller sub-matrices (tiles) of size **T x T** that fit into fast **on-chip shared memory**. 

- Threads in a block cooperatively load one tile of M and one tile of N from global memory into shared memory. 

- Every thread in that block then reuses those loaded values T times to compute a partial dot product before moving to the next pair of tiles. 

**Working**: 

First we need to see exactly how much memory bandwidth we waste in a standard, naive matmul. Let's look at the 2 x 2 quadrant of outpuer matrix P, computed by four threads: 
- `thread(0,0)` for **P0,0**
- `thread(0,1)` for **P0,1**
- `thread(1,0)` for **P1,0**
- `thread(1,1)` for **P1,1**

![Naive Matmul](./assets/day7/matmul.png)

Every thread in a naive setup runs its own loop, fetching eleemnts directly from slow Global Memory over and over, with zero coordinations: 

In first iteration 
- `thread(0,0)` fetches **M0,0** and **N0,0** to compute the first part of **P0,0** (in our tiled matmul phase 1, it is the 1).

- `thread(0,1)` fetches the exact same **M0,0** and new **N0,1**. This means **M0,0** was fetched twice. 

- `thread(1,0)` fetches **M1,0** and the exact same **N0,0** (M1,0 * N0,0). This means **N0,0** was fetched twice.

- `thread(1,1)` fetches **M1,0** and the exact same **N0,1** (M1,0 * N0,1).
![Access Order of Memory](./assets/day7/access-order.png)

In a $4 \times 4$ matrix every single element of Matrix M and Matrix N is fetched 4 times by different threads. So what we are doing in naive kernel is: 

Instead of loading an element into fast, on-chip SRAM once and sharing it, we load it and use it in a thread and throw it away, only for a neighboring thread to immediately ask Global Memory for that exact same piece of data. 

With $4 \times 4$ matrices, the 16 threads make a staggering 128 global memory reads to compute 16 outputs, despite the inputs only having 32 total elements. This redundant memory traffic quickly saturates the GPU's memory bandwidth, leaving massive compute resources sitting idle while waiting on data.

![Phase one of the tiled matmul](./assets/day7/phase1.png)
![Phase 2 of the tiled matmul](./assets/day7/phase2.png)

Do exactly same for the other quandrants or tileds of the output matrix. Go back to the naive matmul day and check the output values are same for both ways of matmul, the later one just efficient usage of memory. 

### How efficient is Tiling: 
- In a $4 \times 4$ matrix ($W=4$), the naive kernel uses 16 independent threads that each read an entire row of **M** (4 elements) and an entire column of **N** (4 elements) directly from Global Memory, resulting in **16 x (4+4) = 128** global reads. 

- With **2 x 2** tiling (T=2), the output is divided into 4 thread blocks (4 threads per block) that execute across 4/2 = 2 phases; 
  - in each phase, the entire 4 threads cooperatively load only one **2x2** tile of M (4 reads) and one **2x2** tile of N(4 reads) into shared memory and reuse each element T = 2 times locally. 
  - meaning each block performs 2 phases x (4 + 4) = 16 global reads and all 4 blocks combined perform 4 x 16 = 64 reads. ($\frac{2W^3}{T} = \frac{2 \times 4^3}{2} = 64$, cuts traffic by factor of T = 2). 

- Meanwhile global writes remain unchanged at $\mathbf{16}$ ($W^2$) in both approaches because each of the 16 threads still computes one final output element in its private register and writes it once to Global Memory P at the end. 

![Naive vs Tiled Matmul](./assets/day7/naive-tiled.png)
![Comparison of Naive vs Tiled Matmul](./assets/day7/comparison.png)

### Tiled Matmul kernel 
```cpp
#define TILE_WIDTH 2

__global__ void matMulKernel(float* M, float* N, float* P, int Width){ 
    //Width: of the matrix, here 4

    // one tile-worth of M and one tile-worth of N, 
    // shared by every thread in the block(scope). 
    __shared__ float Mds[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Nds[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x; //block column position
    int by = blockIdx.y; //block row position, 

    //every thread in the same block has the same bx and by. 

    int tx = threadIdx.x; //column position of thread within the block. 
    int ty = threadIdx.y; //row position within the block. 

    int Row = by * TILE_WIDTH + ty; // global row index of the thread
    int Col = bx * TILE_WIDTH + tx; // global column index of the thread

    float Pvalue = 0; 
    //one iteration per tile. 
    for (int ph = 0; ph < Width/TILE_WIDTH; ++ph){
        
        Mds[ty][tx] = M[Row*Width + ph*TILE_WIDTH + tx];
        //Mds[1][0] = M[1*4 + 0*2 + 0] = M[4] = M1,0

        Nds[ty][tx] = N[(ph*TILE_WIDTH + ty)*Width + Col];
        //Nds[0][1] = N[(0*2 + 0)*4 + 1] = N[1] = N0,1

        __syncthreads();
        //read-after-write dependence(true dependence): threads must wait until 
        // for data to be written to the proper place by other threads 
        // before they try to read it. 

        for (int k = 0; k < TILE_WIDTH; ++k) {
            Pvalue += Mds[ty][k] * Nds[k][tx];
        }
        __syncthreads();
        // write-after-read dependence(false dependence): thread 
        // must wait for the data to be read by all threads that 
        // need it before overwriting it. 
    }

    //global, the full complete value is writen here, not the half dot product value. 
    P[Row*Width + Col] = Pvalue; 
}
```


## Day 8: Boundary Checks in Tiled MatMul
In our matmuls, both naive and tiled, we assumed square matrices whose width is an exact multiple of `TILE_WIDTH`. In real workload, and especially when testing non-multiples like `Width=3` with `TILE_WIDTH=2`, two things happen: 

- For `W=4 and TILE_WIDTH=2`phases are `4/2=2`. In `3x3` case, normal integer division truncates (`3/2=1`), which skips the final column/row in `3x3` matrix. To cover the tail elements, the phase count is `(Width + TILE_WIDTH - 1) / TILE_WIDTH` which gives 2 for this configuration. 

- Launching enough `2x2` blocks to cover a `3x3` matrix creates a `4x4` thread grid, leaving extra threads at index `3`.  Guarding global reads with `0.0f` padding and guarding global writes prevents silent row-wraps, out-of-bounds memory reads, and invalid writes. 


### How to Handle Boundary Checks Safely 
Instead of skipping shared-memory writes (which would leave stale or garbage values inside `Mds` or `Nds` for `Pvalue += Mds[ty][k] * Nds[k][tx]`), every thread in the block still participates in the load step and writes 0.0f when its source coordinate is out of bounds. Adding 0.0f during the k loop leaves the partial dot product unchanged without reading invalid global memory.

![Boundary Checks and edge case](./assets/day8/boundarycheck.png)

We add three guards here: 
1. Boundary check for M: valid row **(Row < Width)** and valid column **(mCol < Width)**.
    ```cpp
    if (Row < Width && mCol < Width){
        Mds[ty][tx] = M[Row * Width + mCol];
    } else {
        Mds[ty][tx] = 0.0f; 
    }
    ```

2. Boundary check for N: valid row **(mRow < Width)** and valid column **(Col < Width)**
    ```cpp
    if (nRow < Width && Col < Width){
        Mds[ty][tx] = M[nRow * Width + Col];
    } else {
        Mds[ty][tx] = 0.0f; 
    }
    ```

    ![Boundary Checks and edge case](./assets/day8/M-array.png)

3. Boundary check for P: only valid output coordinates write back to global memory. 
    ```cpp
    if (Row < Width && Col < Width){
        P[Row * Width + Col] = Pvalue; 
    }
    ```

### The Kernel
```cpp
# define TILE_WIDTH 2 

__global__ void matMulKernel(float* M, float* N, float* P, int Width){
    __shared__ float Mds[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Nds[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x;
    int by = blockIdx.y; 
    
    int tx = threadIdx.x; 
    int ty = threadIdx.y; 

    float Pvalue = 0.0f; 

    // ceiling division ensurs partial tiles
    int numPhases = (Width + TILE_WIDTH - 1) / TILE_WIDTH; 

    for (int ph = 0; ph < numPhases; ++ph){
        int mCol = ph * TILE_WIDTH + tx; 
        int mRow = ph * TILE_WIDTH + ty; 

        if(Row < Width && mCol < Width){
            Mds[ty][tx] = M[Row * Width + mCol];
        } else {
            Mds[ty][tx] = 0.0f; 
        }

        if(nRow < Width && Col < Width){
            Nds[ty][tx] = N[nRow * Width + Col];
        } else {
            Nds[ty][tx] = 0.0f; 
        }

        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; ++k){
            Pvalue += Mds[ty][k] * Nds[k][tx]
        }

        __syncthreads();
    }

    if(Row < Width && Col < Width){
        P[Row * Width + Col] = Pvalue; 
    }
}
```

## Day 9: Roofline and Arithmetic Intensity 
- **FLOP(floating point operation)**: one math calculation like an addition or multiplication. FLOPs/s measures how fast the GPU can do math. 

- **Memory bandwidth**: How fast data can travel between the GPU's main memory(HBM/GDDR) and the compute units, measured in bytes/second. 

- **Arithmatic Intensity**: How much math you do per byte of data moved from global memory. 

$$\text{Arithmetic Intensity} = \frac{\text{Total FLOPs}}{\text{Total Bytes Moved}}$$

- If you fetch a heavy box of numbers and do lots of math on it before fetching the next one, arithmetic intensity is high. If you fetch numbers just to copy or add them once and put them back, arithmetic intensity is low.

A GPU's maximum possible speed has two limits: 
1. **Memory-bound**: Arihmetic intensity is low, which means little math is performed per byte. The compute cores sit waiting for data to arrive from memory. 

2. **Compute-bound**: Arithmetic intensity is high (lots of math for every byte moved). Data arrives fast enough to keep the cores busy. 

![Roofline Model](./assets/day9/roofline.png)

### The Ridge point: 
The Ridge Point is the exact turning point where the sloped memory-bandwidth line meets the flat compute ceiling. It tells you the minimum arithmetic intensity a workload needs to reach full compute speed.$$\text{Ridge Point (FLOPs/byte)} = \frac{\text{Peak Compute (FLOPs/s)}}{\text{Peak Memory Bandwidth (Bytes/s)}}$$

**Using H100 80GB VRAM GPU**: 
- Peak Memory Bandwidth (HBM3): $3.35\text{ TB/s} = 3.35 \times 10^{12}\text{ bytes/s}$
- Peak Dense Compute (FP16 / BF16 Tensor Cores): $989\text{ TFLOPS} = 989 \times 10^{12}\text{ FLOPs/s}$


$$\text{Ridge Point} = \frac{989 \times 10^{12}\text{ FLOPs/s}}{3.35 \times 10^{12}\text{ bytes/s}}$$

$$\text{Ridge Point} = \frac{989}{3.35} \approx \mathbf{295.2\text{ FLOPs/byte}}$$


### What this number means 
- If Arithmetic Intensity $< 295.2\text{ FLOPs/byte}$: Your kernel is memory-bound. Its max achievable performance is limited by:
$$\text{Attainable Performance} = \text{Arithmetic Intensity} \times 3.35\text{ TB/s}$$

- If Arithmetic Intensity $> 295.2\text{ FLOPs/byte}$: Your kernel is compute-bound, capped near the GPU's compute ceiling (up to $989\text{ TFLOPS}$ for dense FP16/BF16).

<br/>

| Precision Mode | Peak Compute | Memory Bandwidth | Ridge Point |
| :--- | :--- | :--- | :--- |
| **FP16 / BF16 (Dense)** | $989\text{ TFLOPS}$ | $3.35\text{ TB/s}$ | $\approx 295.2\text{ FLOPs/byte}$ |
| **FP8 (Dense)** | $1,979\text{ TFLOPS}$ | $3.35\text{ TB/s}$ | $\approx 590.7\text{ FLOPs/byte}$ |
| **FP32 (CUDA Cores)** | $67\text{ TFLOPS}$ | $3.35\text{ TB/s}$ | $\approx 20.0\text{ FLOPs/byte}$ |


## Day 10: Reduction
A reduction turns a list of values into one value with a binary operator: sum, max, min, product. It appears in LLM inference: softmax (max and sum per row), RMSNorm and LayerNorm(sum of squares, mean), argmax and top-k in sampling, vector norms. These operations are memory-bound: read the data once, do little math. 

If we do these operations in sequential way, it takes N-1 steps, which is inefficient and extremely memory bound. 

Parallel version: apply the operator to pairs at the same time, then to the results and so on. N values need `log2(N)` steps. 


![Parallel tree in reduction](./assets/day10/parallel-tree.png)

For example: `N = 1024`, 10 steps. Step 1 needs 512 threads, the last step needs 1. The hardware is under-used at the end of the tree. 

- One thing to remember, operator must be associative (parenthesis can move). To also reorder the operands it must be commutative. Sum, Max, Min and Product are both. Subtraction is neither. 

- Floating point addition is not exactly associative. A different tree gives a slightly different last digit. With atomics, the order changes from run to run, so the result can change between runs. This matters for reproducible inference.

### Simple Kernel (divergent)
Here thread t owns input[2t], the stride goes 1, 2, 4, 8,... Only threads with `threadIdx.x % stride == 0` work. 

```cpp
__global__ void simplesum(float* input, float* output){
    
    unsigned int i = 2 * threadIdx.x; 

    for (unsigned int stride = 1; stride <= blockDim.x; stride *= 2){
        if(threadIdx.x % stride == 0){
            input[i] *= input[i + stride];
        }

        __syncthreads();
    }

    if(threadIdx.x ==0){
        *output = input[0];
    }
}
```

- **Control divergence**: the active threads get farther apart each step. Iteration 1: half of every warp is idle. Iteration 6: only 1 of 32 threads in a warp works(31/32 wasted). For 256 elements the efficiency is 255/864 = 30%. 

$$\text{Efficiency} = \frac{\text{Total Active Threads (Committed Operations)}}{\text{Total Execution Resources Consumed (Active Warps} \times 32\text{)}}$$

- for an input size of N = 256: 
    - threads launched: N/2 = 128 
    - warps launched: 128/32 = 4 warps 
    - total useful additions: N - 1 = 255

- A GPU schedules warps in lockstep, if even 1 thread in a 32-thread warp is active, the hardware must execute the entire warp of 32 threads (wasting the other 31 slots)

- **Memory divergence**: neighbouring threads access addresses 2 * stride apart, so global memory accesses are not coalesced, and every step reads and writes global memory.

### Convergent kernel 
We can improve the above simple kernel, by keeping the active threads together. The stride starts at blockDim and halves. Active threads are `threadIdx.x < stride`. Thread i owns `input[i]`.

```cpp
unsigned int i = threadIdx.x;

for (unsigned int stride = blockDim.x; stride >= 1; stride /= 2) {
    if (threadIdx.x < stride) {
        input[i] += input[i + stride];
    }

    __syncthreads();
}
```
![Control divergence](./assets/day10/divergence.png)

Now in the second kernel active threads are consecutive, so a whole warp is either active or idle. No divergence until fewer than 32 threads are left(the last 5 iterations). Now efficiency for 256 elements: 255/384 = 66%. 

Accesses are coalesced. 

### Shared Memory 
- The problem in the above kernel is that it writes partial sums to global memory and reads tham again for next iteration. We need to avoid this: each thread loads two elements from global memory, adds them and stores the sum in shared memory. All later steps use shared memory. 

```cpp
__shared__ float s[BLOCK_DIM];
unsigned int t = threadIdx.x;

s[t] = input[t] + input[t + BLOCK_DIM];   

for (unsigned int stride = BLOCK_DIM / 2; stride >= 1; stride /= 2) {
    __syncthreads();
    if (t < stride) s[t] += s[t + stride];
}
```

- Global accesses: N reads and 1 write, all coalesced. For 256 elements: 36 requests drop to 9. But the cost is one `__syncthreads()` per step.

More will be shared on reduction and warp primitives tomorrow. 


## Day 11: Warp Primitive and Reduction 
Yesterday, we saw how parallel reduction works using a tree pattern. We fixed control divergence by keeping active threads packed together, and we used shared memory so threads didn't have to keep reading and writing slow global memory at every step.

Even with shared memory, our Day 10 kernel still has one big annoyance: every single step in the loop needs `__syncthreads()`. Every time threads add two numbers in shared memory, the entire block has to stop and wait at a barrier before moving to the next step.

Today we will try to optimize it further and remove the barriers. 

### Warp-Level Primitives: 
In our shared memory reduction tree, the number of active threads gets cut in half at every step (`stride` halves each iteration). Once `stride` reaches 32 and drops to 16, 8, 4, 2, 1, only one single warp, `warp 0`, is still doing any work. 

When only one warp is left working: 
- We don't need `__syncthreads()`: The 32 threads are already moving in lockstep. If we ever need a lightweight check inside a warp, CUDA provides `__syncwarp()`, which synchronizes just those 32 threads and brings diverged threads back together. 

- We don't need shared memory: threads inside the same warp can read values straight out of each other's registers, which are faster than shared memory. 


To pass data directly from one thread's register to another's, CUDA gives us warp shuffle instructions. For reduction, we use `__shfl_down_sync`. 

```cpp
T __shfl_down_sync(unsigned mask, T var, unsigned int delta);
```

Think of the 32 threads in a warp as 32 people standing in a line, numbered `0` though `31`(inside a warp this position is called **lane index** calculated as `threadIdx.x % 32)

- `mask (0xffffffff)`: tells the GPU which lanes are participating. `0xffffffff` in hexadecimal is thiry-two `1s` in binary, meaning all 32 threads in a warp take part. 

- `var`: the local variable sitting in each thread's register that it is offering to share. 
- `delta`: how far down the line to reach. Thread `i` grabs `var` from thread `i + delta`(If i + delta goes past 31, thread i just gets its own value back.). 

```cpp 
__device__ __forceinline__ float warp_reduce_sum(float val){
    for (int stride = 16; stride > 0; stride /= 2){
        val += __shfl_down_sync(0xffffffff, val, stride);
    }
    return val; 
}
```

Every thread technically returns a number, but only lane 0 holds the complete sum of all 32 threads. The other lanes only hold partial leftovers.

CUDA also offers other warp primitives for different situaions: 
- `__shfl_up_sync` and `__shfl_xor_sync` for different shuffle patterns
- `__any_sync`, `__all_sync`, `__ballot_sync` to check conditions across a warp, and 
- hardware-accelarated integer reductions like `__reduce_add_sync`


### Cutting Out Almost ALL Shared Memory 
A thread block (say, 1024 threads) is just a collection of 32 independent warps. Instead of making all 1024 threads talk to each other through shared memory at every step, we can split the block's work into two clean stages:

1. Stage 1 (**every warp reduces itself**): each thread loads two elements from global memory and adds them in a register. Then, every warp in the block immediately runs `warp_reduce_sum` on its own 32 values. No shared memory. No barriers. At the end of stage 1, lane 0 of every warp holds that warps total sum. 

2. The  Bride (One single barrier): Lane 0 of each warp (`threadIdx.x % 32 == 0`) writes its warp's partial sum into a tiny shared memory array (only 32 floats max, since a block has at most 1024/32 = warps). Then we call `__syncthreads()` once so all warps finish writing. 

3. Stage 2 (Warp 0 finishes the job): Only warp 0 (`threadIdx.x < 32`) steps up. Its 32 threads load the 32 warp sums from shared memory (if the block had fewer than 32 warps—say, 256 threads = 8 warps—the extra lanes simply load `0.0f` so they don't affect the sum)

```cpp
__global__ void TwoStageReductionKernel(float* input, float* output){
    unsigned int t = threadIdx.x; 

    //load two values from global mem, and add them in a register 
    float val = input[t] + input[t + blockDim.x]

    //very warp reduces its 32 values using registers only, kernel from the above. 
    val = warp_reduce_sum(val);

    //lane 0 of each warp saves its warp sum to shared memory 
    __shared__ float partial[32]; //max 32 warps in a 1024-thread block 

    if(t % 32 == 0){
        partial[t/32] = val; 
    }

    __syncthreads();

    if (t < 32){
        float warp_sum = (t < blockDim.x / 32) ? partial[t] : 0.0f;
        warp_sum = warp_reduce_sum(warp_sum);

        if(t == 0){
            *output = warp_sum; 
        }
    }
}
```

You might notice a trade-off here: during Stage 1, every warp runs 5 shuffle steps, and in the later steps of those shuffles, half the lanes inside each warp aren't doing useful work. In our older kernel, entire warps shut down early instead of running partially empty.

So why does the two-stage kernel still win? Because once the data is loaded from global memory, reduction is latency-bound, not compute-bound. The GPU spends most of its time waiting on memory and synchronization barriers rather than doing math. Removing repeated shared memory trips and `__syncthreads()` barriers eliminates long-latency stalls, making the kernel noticeably faster in practice.


### Making Each Thread Do More Upfront Work 
A GPU only has a fixed number of SMs and can only run a certain number of thread blocks at the exact same time. If you have millions of elements and launch thousands of blocks, the GPU has to run them in waves—executing one batch of blocks, waiting for them to finish, and then running the next batch (serializing the extra blocks).

Think about what happens inside every single block we launch:
- In the very first step, 100% of the threads are busy adding two numbers.
- In all the remaining steps of the reduction tree, half the threads drop out at each level. The hardware is mostly idle, yet it still has to step through the tree and pay for synchronization barriers.

#### How To Implement 
Instead of each thread adding just 2 elements before entering the reduction tree, we giv each thread a `COARSE_FACTOR` (say 2, or 4) so it adds `COARSE_FACTOR * 2` elements sequentially in a simple loop first: 

```cpp
unsigned int segment = COARSE_FACTOR * 2 * blockDim.x * blockIdx.x;
unsigned int i = segment + threadIdx.x;

float val = input[i];
for (unsigned int c = 1; c < COARSE_FACTOR * 2; ++c) {
    val += input[i + c * blockDim.x];
}
// Now pass 'val' into the two-stage warp reduction!
```

Suppose we have two blocks' worth of work. Without coarsening, the GPU runs two separate blocks—taking 8 total steps (only 2 steps with full thread utilization, and 6 under-utilized steps with barriers). With a coarsening factor of 2, one block handles all that work in 6 steps (3 steps at 100% utilization with zero barriers, and only 3 tree steps).

Tomorrow we will try to study some simple GPU kernels which are very important in our LLM-inference journey. 

## Day 12: Some Basic Kernels 
We had some basic kernel on vector addition, now we will start with matrix addition now. 

### Matrix Addition 
It computes a pointwise sum of two matrices, `C[i,j] = A[i,j] + B[i, j]`. Unlikely vector addition here the 2D coordinate must be flattened onto a row-major buffer.  

![Matrix Addition](./assets/day12/mat-addition.png)

In 2D coordinates we can use these two indexes for traversing the threads in the grid, having many blocks. 

```
j = blockIdx.x * blockDim.x + threadIdx.x; 
```

```
i = blockIdx.y * blockDim.y + threadIdx.x; 
```

The offset of the specific thread in grid will be: 
$$\text{offset} = i \times N + j$$

Here N is the number of columns in the matrix and M the rows. 

Always guard edge/overhang threads with `if(i < M && j < N>)` to avoid out-of-bounds reads/writes. 
```cpp
__global__ void matrixAddition(const float* A, const float* B, float* C, int M, int N){
    int i = blockIdx.y * blockDim.y + threadIdx.y; // along rows
    int j = blockIdx.x * blockDim.x + threadIdx.x; // along cols

    if(i < M && j < M){
        int idx = i * N + j; 
        C[idx] = A[idx] + B[Idx];
    }
}
```

This kernel is deeply memory-bandwidth bound. For 4-byte floats, each output element takes `2 loads` + `1 store` = `3 * 4` = `12 bytes` and the operation is just 1(1 addition). 


$$\text{Arithmetic Intensity} = \frac{1\text{ FLOP}}{12\text{ bytes}} \approx 0.083\text{ FLOP/byte}$$

$$\text{Total Data Moved} \approx 12MN\text{ bytes}$$


### Sigmoid 
Sigmoid applies a pointwise non-linearity over $N$ floats in device memory (float = 4 bytes):$$\text{output}[i] = \frac{1}{1 + e^{-\text{input}[i]}}, \quad i \in [0, N)$$

Each thread computes one global element index using a 1-D grid of 1-D blocks. 

$$\text{idx} = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}$$

Because the grid rounds up to a multiple of 256, tail threads with idx >= N must be guarded. 



![Sigmoid kernel](./assets/day12/sigmoid.png)


```cpp
__global__ void sigmoid_kernel(const float* input,
                               float* output,
                               int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
   
   if (idx < N) {
        float x = input[idx];
        // expf() evaluates e^(-x) using hardware Special Function Units (SFUs)
        output[idx] = 1.0f / (1.0f + expf(-x));
    }
}
```

Arithmetic Intensity & Bottleneck: expf runs on the GPU's Special Function Unit (SFU) across a few instructions, giving roughly ~12 effective FLOPs per element:

$$\text{Arithmetic Intensity} \approx \frac{12\text{ FLOP}}{8\text{ bytes}} = 1.5\text{ FLOP/byte}$$


**Latency Hiding & Overlap**: Global memory latency takes hundreds of cycles. The SM hides this by switching between resident warps while others wait on DRAM, and SFU expf work on active warps overlaps with memory traffic from other warps. There are no data-dependent branches, so there is no warp divergence.


### ReLU 
![ReLU activation function](./assets/day12/ReLU.png)

ReLU clamps negative values to zero and passes positive values straight through over $N$ floats in device memory:

$$\text{output}[i] = \max(\text{input}[i], 0), \quad i \in [0, N)$$

Using the same way: 
$$\text{idx} = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}$$

```cpp
__global__ void relu_kernel(const float* input,
                            float* output,
                            int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // branchless clamp: avoids SIMT warp divergence
        output[idx] = fmaxf(input[idx], 0.0f);
    }
}
```


Arithmetic Intensity & Bottleneck: With roughly 1 comparison-select ("1 FLOP") per 8 bytes moved:

$$\text{Arithmetic Intensity} \approx \frac{1\text{ FLOP}}{8\text{ bytes}} = 0.125\text{ FLOP/byte}$$

### Tanh 
Tanh (Hyperbolic Tangent) maps input elements to the range $(-1, 1)$ over $N$ floats in device memory:

$$\text{output}[i] = \tanh(\text{input}[i]), \quad i \in [0, N)$$

Each thread calculates its global index:
$$\text{idx} = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}$$

```cpp
__global__ void tanh_kernel(const float* input, float* output, int N){
    int idx = blockIdx.x * blockDim.x + threadIdx.x; 
    if(idx < N){
        //using the hardware intrinsic tanhf() for speed and stability
        output[idx] = tanhf(input[idx])
    }
}
```
![Tanh](./assets/day12/tanh.png)


Each element results in one 4-byte global load `(input[idx])` and one 4-byte global store `(output[idx])`, totaling 8 bytes/element ($8N$ bytes overall). Because consecutive threadIdx.x lanes access consecutive addresses, warps issue fully coalesced memory transactions. Intermediate calculation happens in registers—no shared memory is needed.

with ~12 effective FLOPs (the cost of the `tanhf` SFU instruction) per 8 bytes moved. 

$$\text{Arithmetic Intensity} \approx \frac{12\text{ FLOP}}{8\text{ bytes}} = 1.5\text{ FLOP/byte}$$


### LeakyReLU 
Leaky ReLU applies a piecewise linear function to $N$ floats in device memory, passing positive values and scaling negative values by a constant slope $\alpha$:

$$\text{output}[i] = \begin{cases} \text{input}[i] & \text{if input}[i] > 0 \\ \alpha \cdot \text{input}[i] & \text{if input}[i] \le 0 \end{cases}, \quad i \in [0, N)$$


Each thread calculates its unique global index: 

$$\text{idx} = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}$$

```cpp
__global__ void leaky_relu(const float* input, float* output, int N, float alpha){
    int idx = blockIdx.x * blockDim.x + threadIdx.x; 

    if (idx < N){
        float x = input[idx]; 
        output[idx] = (x > 0.0f) ? x : alpha * x; 
    }
}
```

Each element generates one 4-byte global load `(input[idx])` and one 4-byte global store `(output[idx])`, totaling 8 bytes/element ($8N$ bytes overall). Because consecutive threadIdx.x lanes access consecutive memory addresses, warps issue fully coalesced global memory transactions.

![Leaky ReLU](./assets/day12/LeakyReLU.png)


The slope $\alpha$ is passed by value as a kernel argument. Every thread receives this single value, which resides in a register for the kernel's duration. This is highly efficient as it requires zero global memory access for the parameter itself.

The kernel performs ~3 FLOPs (one compare, one select, one multiply) per 8 bytes moved:
$$\text{Arithmetic Intensity} \approx \frac{3\text{ FLOP}}{8\text{ bytes}} = 0.375\text{ FLOP/byte}$$

Writing the clamp as a ternary (x > 0 ? x : alpha * x) or if/else can be risky. However, for short conditionals, the compiler often generates predicated instructions rather than actual control-flow branches. This means every lane in the warp executes both sides of the operation, but only commits the result where the predicate is true, preventing warp serialization. The fmaxf intrinsic is generally incorrect for Leaky ReLU unless $\alpha$ is constrained between 0 and 1.


## Day 13: Softmax Kernel 
Unlike elementwise maps, that we did in the previous day's kernels, **softmaax** is a row-parallel normalization: no single output can be finalized until the entire row's maximum and sum of shifted exponentials are known. 

In math textbooks, Softmax is written directly over raw scores $x_i = \text{input}[i]$:$$\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_{j=0}^{N-1} e^{x_j}}$$

Multiplying the numerator and denominator of the textbook formula by  $e^{-m}$ leaves the fraction unchanged:

$$\frac{e^{-m} \cdot e^{x_i}}{e^{-m} \cdot \sum_{j=0}^{N-1} e^{x_j}} = \frac{e^{x_i - m}}{\sum_{j=0}^{N-1} e^{x_j - m}}$$

Where $m = \max_{j} x_j$, the maximum of the row.

Withtout subtracting **m**, large logits can cause $\exp(\text{input}[j])$ to overflow `float32` to `inf`, producing `NaN` in the division. Subtracting **m** shifts the largest value to $\exp(0) = 1.0$. 

**m** depends on the whole array, you cannot compute $\exp(\text{input}[i] - m)$ until the max pass finishes, and you can't write $\text{output}[i]$ until the sum pass finishes.

![Softmax](./assets/day13/softmax.png)

### Coopeartive Block Reduction Strategy 
For a 1-D vector of length $N$, a standard pattern is to assign a single thread block to own the entire row. Because the block size (e.g., 256 threads) is typically much smaller than the row length $N$, threads cooperate to reduce the row.

This process proceeds in distinct, multi-pass stages, where synchronization is essential.

### 1. Local Sweep and Shared Memory Write 
Collapse the large input vector into smaller partial results that fit into shared memory. Each thread in the block does not process just one element. Instead, it processes multiple elements in a loop, striding by the block's size: `idx = tid; idx < N; idx += blockDim.x`. 

As the thread iterates through its slice, it maintains a local running result (e.g., a local maximum). After finishing its entire slice, each thread writes its single, final partial result to a specific index in a __shared__ memory array.

### 2. Shared Memory Tree Reduction 
Combine the partial results (now in the shared memory) into a single value for the block. The block performs a parallel tree reduction (or "butterfly" reduction) in shared memory. This collapses the partials in $\log_2(\text{blockDim.x})$ steps rather than a linear scan.

In each step, the number of active threads halves. The stride between threads being combined also halves, starting at `blockDim.x / 2` and reducing down to 1

You must place a __syncthreads() barrier at every pass boundary.

### Worked Walkthrough: `input = [1, 3, 2, 5], N = 4`
- Max Pass: Tree Reduction folds `[1, 3, 2, 5]` in $\log_2 4 = 2$ steps $\rightarrow$ [2, 5] $\rightarrow$ m = 5. Here stride is 2, therefore we pair third element with first. 

- Each thread computes $\exp(\text{input}[i] - 5) \approx [0.018, 0.135, 0.050, 1.0]$, which tree-reduces to sum ≈ 1.203

- Write pass: Each thread divides its shifted exponential by 1.203, yielding $\approx [0.015, 0.112, 0.041, 0.832]$ (summing to 1.0).

```cpp
__global__ void softmax_kernel(const float* input, float* output, int N){
    extern __shared__ float sdata[]; //dynamically sized shared-mem array 
    int tid = threadIdx.x; 
    int block_size = blockDim.x; 

    // local max over strided elements 
    float local_max = -FLT_MAX; 
    for (int i = tid; i < N; i += block_size){
        local_max = fmaxf(local_max, input[i]);
    }

    //write each thread's local maximum into its slot in shared memory.
    sdata[tid] = local_max; 
    __syncthreads()

    // tree reduction for block max 
    for (int stride = block_size/2; stride > 0; stride >>=1){
        if(tid < stride){
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + stride]);
        }
        __syncthreads();
    }

    float row_max = sdata[0];
    __syncthreads();

    // local sum of exp(x - row_max)
    float local_sum = 0.0f; 
    for (int i = tid; i < N; i += block_size){
        local_sum += expf(input[i] - row_max);
    }
    sdata[tid] = local_sum; 
    __syncthreads();


    // tree reduction for block sum 
    for(int stride = block_size / 2; stride > 0; stride >>= 1){
        if(tid < stride){
            sdata[tid] += sdata[tid + stride];
        }
        
        __syncthreads();
    }

    float row_sum = sdata[0];
    __syncthreads();


    // normalize and write output
    for (int i = tid; i < N; i += block_size) {
        output[i] = expf(input[i] - row_max) / row_sum;
    }
}
```

At roughly $\sim 5\text{ FLOPs}$ per $8\text{ bytes}$ moved ($\sim 0.6\text{ FLOP/byte}$), Softmax sits well below modern GPU roofline ridge points—so it is memory-bandwidth bound at scale.


## Day 14: How Computer Store Numbers 
Computers use two fundamentally different ways to represent numbers: Integers (whole numbers) and Floating-Point (numbers with decimals).

### Integers(INT)
An integer uses all its bits to count whole steps, like ticks on a ruler.
- Super fast math, tiny memory footprint. 
- but cannot represent decimals (eg. 0.456), and has a strict maximum limit. If a number exceeds that limit, it breaks(overflow). 

![INT representation](./assets/day14/int.png)


### Floating-Point(FP)
To store both tiny decimals and massive numbers, computers use scientific notation: 
$$\text{Value} = (-1)^{\text{Sign}} \times 2^{\text{Exponent}} \times (1 + \text{Mantissa})$$


![Values](./assets/day14/Values.png)

Because you have a fixed number of bits (e.g., 16 bits), giving more bits to the Exponent gives you a wider Range (less chance of crashing during training), while giving more bits to the Mantissa gives you higher Precision (less rounding error).


![Floats](./assets/day14/list.png)

Modern LLM systems also rely on microscaling and block-quantized formats like **NVFP4**, **MXFP4**, **MXFP6**, and **MXFP8**—which pair tiny 4-bit to 8-bit elements with shared block scale factors to protect reasoning accuracy and shrink VRAM for large models. We will study how those work later in this journey.

### Comparison table 
![Floats](./assets/day14/comparison.png)

## Day 15: GEMM 

### GEMM Basics 
General Matrix Multiplication (GEMM) is the core operation for neural network linear layers. It is mathematically defined as:
$$C = \alpha(A \times B) + \beta C$$

-  $A$, left input matrix, has shape $(M, K)$
- $B$, right input matrix, has shape $(K, N)$
- $C$, the accumalator has shape $(M, N)$

![General MatMul](./assets/day15/GEMM.png)


Computes matrix product $A \times B$, scales it by $\alpha$, and adds existing matrix $C$ scaled by $\beta$, all in one kernel call without extra memory round-trips

- $\alpha$ (Alpha) is a scaling factor, applied to the raw product $(A \times B)$. It is typically set to 1.0, but can be used to scale activation or gradient updates during backpropagation.

- $\beta$ (Beta) & $+ C$ controls how the result is combined with the pre-existing values in the target buffer $C$.

    - $\beta = 0$ (Overwrite): Composed as $C = \alpha(A \times B)$. It bypasses reading the old memory of $C$ entirely, overwriting it cleanly with the new results. Good for forward passes where the output doesn't accumulate.

    - $\beta = 1$ (Accumulation): Composed as $C = \alpha(A \times B) + C$. Accumulates the scaled result into the existing $C$ matrix in-place. Crucial for combining bias additions, residual connections (like skip connections in Transformers), or summing partial block updates without needing a separate extra memory copy step.

    - Other $\beta$ values: Scale the old buffer before adding (used in momentum, weighted averaging, and blending updates).

A standard matrix multiplication (like PyTorch’s A @ B or torch.matmul) defaults to $\alpha = 1.0$ and $\beta = 0.0$.

---

### FLOP Count and Arithmetic Intensity 
Each of the $M \times N$ elements in output matrix $C$ is a dot product of length $K$ ($K$ multiply-add pairs). Treating 1 multiply + 1 add as 2 FLOPs gives, for $M \times N$ elements :

$$C_{i,j} = \sum_{p=1}^{K} A_{i,p} \cdot B_{p,j}$$

- There are $K$ terms in this sum ($p = 1, 2, \dots, K$).
- Each term does 1 multiplication ($A_{i,p} \cdot B_{p,j}$) and 1 addition (adding it to the running sum).
- That is $2 \times K$ FLOPs for just one element of $C$.

So it will become: 

$$\text{FLOPs} = (M \times N) \times (2 \times K) = 2 \times M \times N \times K$$

$$\text{Bytes}_{\text{HBM}} \approx s_A M K + s_B K N + s_C M N$$

And: 

$$\text{Arithmetic Intensity} = \frac{\text{FLOPs}}{\text{Bytes transferred from HBM}}$$

So it becomes: 

$$I_{A \times B} \approx \frac{2MNK}{s_A M K + s_B K N + s_C M N}$$

Here $s_A, s_B, s_C$ be the byte sizes per element of $A$, $B$, and $C$ (for example, $2$ bytes for FP16/BF16, $4$ bytes for FP32, $1$ byte for FP8/INT8).


--- 

### When $\alpha$, $\beta$, and $+ C$ are included? 
The definition is the same ($\text{FLOPs} / \text{Bytes transferred from HBM}$), but the exact numerator and denominator shift slightly once $\alpha$, $\beta$, and $+ C$ are included.

### 1. FLOPs
- Matrix product ($A \times B$): $2MNK$ FLOPs.
- Scaling & accumulation ($\alpha$, $\beta$, $+ C$): Scaling by $\alpha$, scaling old $C$ by $\beta$, and adding them adds at most $O(MN)$ elementwise FLOPs (e.g., $2MN$ or $3MN$ FLOPs).
- For large matrices, $2MNK \gg O(MN)$, so $2MNK$ is still the dominant FLOP count, though strictly speaking, the extra $O(MN)$ ops exist, so:

<br/>


$$\text{FLOPs} \approx 2MNK + O(MN)$$

### 2. Bytes Transferred from HBM 
This is where $\beta$ and $+ C$ actually make a noticeable difference, especially when $M$ and $N$ are large or when $K$ is small:

- If $\beta \neq 0$ (e.g., $\beta = 1$): you must read existing $C$ from HBM and write the updated $C$ back to HBM, adding $\approx 2 \cdot \text{sizeof}(C) \cdot MN$ bytes of traffic for buffer $C$ instead of $1 \times$ write.

$$\text{Bytes} \approx \text{sizeof}(A)\cdot MK + \text{sizeof}(B)\cdot KN + 2 \cdot \text{sizeof}(C)\cdot MN$$

$$\text{Bytes}_{\text{HBM}} \approx s_A M K + s_B K N + 2 s_C M N$$

### 3. Arithmetic Intensity 
$$I_{\beta \neq 0} \approx \frac{2MNK + O(MN)}{s_A M K + s_B K N + 2 s_C M N}$$

---

### Conclusion 
Large $K$ / large square shapes: The extra $C$ read/write and scalar math are small relative to $A$, $B$, and $2MNK$, so arithmetic intensity is essentially unchanged.

Small $K$ or large output $M \times N$ with $\beta \neq 0$: Reading old $C$ increases HBM byte traffic, which slightly lowers arithmetic intensity compared to $\beta = 0$ (and if $\beta = 0$ is explicitly passed to cuBLAS, it avoids that extra read altogether).


## Day 16: Tensor Cores 
Think of a standard CUDA core as a single worker handling one scalar fused multiply-add (FMA) per clock cycle:

$$d = a \times b + c$$

One thread does one tiny scalar calculation at a time. 

A **Tensor Core** is a specialized matrix engine built right inside each Streaming Multiprocessor (SM). Instead of one thread multiplying two single numbers, an entire 32-thread warp teams up on a single Tensor Core instruction to compute a whole mini-matrix block in 1–2 cycles.

$$D_{M \times N} = A_{M \times K} \times B_{K \times N} + C_{M \times N}$$

![Tensor Cores and Cuda cores](./assets/day16/mma.png)

Moving big numbers around memory is slow and expensive. Tensor Cores speed things up using mixed precision:

- **Inputs ($A, B$)** in lower precision: Formats like FP16, BF16, TF32, FP8, or INT8 take fewer bits per value. Smaller values mean lower memory traffic, more data fitting in caches, and much higher math throughput per cycle.

- **Accumulation ($C, D$)** in higher precision: While multiplying across a long inner dimension $K$, adding lots of small numbers in low precision can cause rounding errors, underflow, or catastrophic cancellation. So the running sum is accumulated in FP32 (or INT32 for integer math) inside the Tensor Core pipeline, and only downcast to narrower precision when written out if needed.


### Tensor Core Instruction Evolution

Tensor Core instructions have scaled from small synchronous warp tiles to wide asynchronous/cooperative tiles backed by faster memory staging:

* **Volta / Turing (`HMMA` / `WMMA`):** Synchronous warp-level MMA (32 threads) on small logical tiles (e.g., $16 \times 16 \times 16$).
* **Ampere (`mma.sync`):** Adds **TF32** (FP32 exponent range, fewer mantissa bits) and **2:4 structured sparsity** (2 zeros per 4 elements to skip half the math).
* **Hopper (`WGMMA`):** Moves to **warpgroup** MMA (128 threads / 4 warps) reading **asynchronously from Shared Memory (`SMEM`)** rather than staging through registers first, scaling tiles up to $64 \times 256 \times 16$.
* **Blackwell (`tcgen05`):** Adds **2-SM cooperative** MMA backed by dedicated **Tensor Memory (`TMEM`)**, scaling tiles up to $256 \times 256 \times 16$.

![Evolution of Tensor Cores](./assets/day16/evolution.png)



## Day 17: GEMM Optimization
When working with GPUs, especially Tensor Cores, the physical dimensions of your matrices (M, N, K) are very critical. Choosing arbitrary numbers like `M = 1003` causes severe performance penalties even though Tensor Cores are technically "on". 

### Alignment Rules and Vectorized Loads 
GPU memory controllers(both HBM and SMEM) prefer wide data transfers, typically 128 bits(16 bytes). 
- **FP16/BF16**: 2 bytes per element. To get a 16-byte transfer, you need to load 8 elements at once. 
- **INT8**: 1 byte per element. You need to load 16 elements at once. 

If your leading dimensions (stride between rows) are not multiples of 8 or 16, the memory controller cannot issue wide vectorize load instructions(`LDG.E.128`). It must fall back to scaler loads, quadrupling instruction overhead and stalling the memory pipeline before math even begins. 

The best practice is to pad leading dimensions to multiple of 8 or 16. For best speed, 64 or 128 to ensure perfect cache alignment.

![Alignment Problem](./assets/day17/alignment.png)

GPUs fetch memory cleanly in 16-byte chunks, so when a row starts aligned on a 16-byte boundary (like 8 FP16 numbers), one wide load fetches the whole group at once. When a row starts off-boundary, a group crosses a boundary line and splits into slower narrow loads.


Here the **leading dimension** is the stride (the number of elements between the start of one row and the start of the next row) in memory. 

Even if your logical matrix has, say, **4095** columns, you allocate extra dummy/unused elements at the end of each row so the stride becomes **4096**. 

![Padding](./assets/day17/padding.png)




### Tile Quantization 
Tensor Core instructions operate on fixed-size "atoms"(smallest single hardware matrix-multiply-accumate(MMA) instruction that a tensor core executes). 

For example, Volta was `16x16x16`, Ampere/Hopper are `16x8x16`. High performance kernels group these atoms into larger fixed-size **Cooperative Thread Array**(CTA) tiles (eg. 128 x 128 x 32 or 256 x 128 x 32).

If your matrix dimension is not an exact multiple of the CTA tile size, the GPU must still launch full tiles for the edge regions. The threads corresponding to the missing data are masked off but still occupy hardware resources and consume compute cycles. 

**For example**: if your CTA tile size is 128 and you need to compute M = 129: 
- Wave 1 computes indices **0 - 127**
- Wave 2 launches to compute only index 128. But it launches a full 128-sized tile. 
- So M = 129 takes almost the same time as M = 256. (2X the compute, but not 2X work).

**One extra thing:** 
Think of GEMM as a set of nested boxes: 
- CTA / Block Tile: a thread block handles a large chunk of the output matrix (for example, 128 x 128 in M x N, steping along K in chunks of 32 or 64)

- Warp Tile (Middle box): Each warp inside that thread block takes a smaller sub-tile. 

- MMA Atom (inner hardware building block): inside the warp, that work is broken down into repeated calls to the fixed-size Tensor Core atom (eg. `16x8x16`)

![Tile Quantization](./assets/day17/tile-quantization.png)

Because GPUs compute in fixed-size CTA tiles made of MMA atoms ($128 \times 128$ here), just one extra row ($M = 129$) forces a second full tile to launch even though 127 of its rows are empty. That makes $M = 129$ take roughly the same tile work as $M = 256$ (two full tiles), so choosing dimensions as multiples of the tile size avoids wasted edge work.


### Wave Quantization 
GPUs execute thread blocks in **waves** across SMs. An A100 has 108 SMs; an H100 has 132 SMs. 
If your grid launch requires 133 thread blocks on an H100: 

- Wave 1: 132 blocks start. (Near 100% utilization).
- Wave 2: 1 block starts alone. (Less than 1% utilization for the wave). This is know as the tail effect. You ideally want thread block counts to be exact multiples of the SM count to keep the GPU fully saturated from start to finish. 



## Day 18. GEMM Kernel

### Naive Kernel 
What I will do here is to first code the very naive version of the GEMM kernel and step by step bring some optimizations. 

$$C = \alpha(A \times B) + \beta C$$


```cpp
__global__ void gemm_naive( const float*  A, const float*  B, float* C, int M, int N, int K, float alpha, float beta ){
    // each thread computes one output element (row, col) of matrix C
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;

        // Dot product of row `row` of A and col `col` of B
        for (int k = 0; k < K; ++k) {
            float a_val = A[row * K + k];
            float b_val = B[k * N + col];
            sum += a_val * b_val;
        }

        // Apply alpha and beta (read old C only if beta != 0.0f)
        if (beta == 0.0f) {
            C[row * N + col] = alpha * sum;
        } else {
            C[row * N + col] = alpha * sum + beta * C[row * N + col];
        }
    }
}
```

Here **K** comes from: 
$$(M \times \mathbf{K}) \times (\mathbf{K} \times N) \to (M \times N)$$

![Naive GeMM](./assets/day18/gemm-naive.png)


- 1 thread process 1 cell of output C: row picks the row in A which we computed using (`row * K + k`) and col picks the column in B (`k * N + col`).

- The problem here is that every iteration of the `for ()` loop reads from global memory (HBM), and `B[]` jumps down rows with stride `N` instead of reading contiguous elements, resulting in low arithmetic intensity and poor memory reuse. 



### Shared Memory Tiled GEMM 
In the Naive GEMM, every thread read `A` and `B` straight from global memory(HBM) on every `k` iteration. To reuse the data at more places we can keep that in shared memory. We have studied shared memory tiling in the matmul section. 

```cpp
constexpr int TILE_SIZE = 16; 

__global__ void gemm_tiled(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta){

    //shared memory tiles for one K-chunk of A and B per block
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x; 
    int ty = threadIdx.y; 
    
    //output coordinates in matrix C 
    int row = blockIdx.y * TILE_SIZE + ty; 
    int col = blockIdx.x * TILE_SIZE + tx; 

    float sum = 0.0f; 

    int num_tiles = (K + TILE_SIZE - 1)/TILE_SIZE; 

    for (int t = 0; t < num_tiles; ++T){
        int a_col = t * TILE_SIZE + tx; 
        int b_row = t * TILE_SIZE + ty; 

        //load A tile from HBM to SMEM
        if(row < M && a_col < K){
            tile_A[ty][tx] = A[row * K + a_col];
        } else {
            tile_A[ty][tx] = 0.0f; 
        }

        //load B tile from HBM to SMEM
        if(col < N && b_row < K){
            tile_B[ty][tx] = B[b_row * N + col];
        } else {
            tile_B[ty][tx] = 0.0f; 
        }

        __syncthreads();

        for (int k = 0; k < TILE_SIZE; ++k){
            sum += tile_A[ty][k] * tile_B[k][tx];
        }

        __syncthreads();

    }

    //write final result back to HBM
    if(row < M && col < N){
        if (beta == 0.0f){
            C[row * N + col] = alpha * sum;
        } else {
            //from the equation
            C[row * N + col] = alpha * sum + beta * C[row * N + col];
        }
    }

}
```

Right now, each thread only computes 1 scalar output of C, and inside the inner k loop it reads 2 shared-memory values(`tile_A[ty][k]` and `tile_B[k][tx]`) for just 1 FMA (2 SMEM reads per 1 FMA). In the next step we will implement register tiling and thread coarsening to mitigate these issues. 


## Day 19: GEMM Optimization 
### Register Tiling and Thread Coarsening 
Register tiling is an optimization in which each CUDA thread computes multiple output elements and keeps their partial results in registers. 

Instead of assigning one output element to a thread, we assign a small output tile to it. For example, instead of computing 1 output per thread, we can compute 4 output elements per thread. 

Our previous kernel uses shared memory tiling, each thread only computes 1 output per thread: 

```cpp
float sum = 0.0f;

for (int k = 0; k < TILE_SIZE; k++) {
    sum += tile_A[ty][k] * tile_B[k][tx];
}
```

In register tiling, suppose four adjacent columns are computed by 1 thread: `C[row][col]`, `C[row][col + 1]`, `C[row][col + 1]`, `C[row][col +  1]`, insted of one accumulator, we have four and each one lives in a register: 

```cpp
float sum0 = 0.0f;
float sum1 = 0.0f;
float sum2 = 0.0f;
float sum3 = 0.0f;
```

![Register Tiling](./assets/day19/thread-work.png)
In GEMM, register tiling is a way of implementing thread coarsening. 
The benefits include: 
- more computation per thread 
- better reuse of loaded data 
- fewer threads needed for the same output tile
- potentially fewer scheduling and indexing overheads 
- more instruction-level parallelism 

Let's take the same `16x16` tile size, 64 threads per block and one thread for four output elements, so: 

```cpp
blockDim.x = 4 
blockDim.y = 16
```
![Register Tiling](./assets/day19/grid.png)

```cpp
constexpr int TILE_SIZE = 16; 
constexpr int COARSEN = 4; 

__global__ void gemm_register_tiled(
    const float* A, 
    const float* B, 
    float* C, 
    int M, int N, int K, 
    float alpha, float beta
){
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE]; 
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x; // 0 to 3 
    int ty = threadIdx.y; // 0 to 15

    //each thread owns four adjacent columns 
    int row = blockIdx.y * TILE_SIZE + ty; 
    int col = blockIdx.x * TILE_SIZE + tx * COARSEN; 

    // four register accumulators 
    float sum0 = 0.0f; 
    float sum1 = 0.0f; 
    float sum2 = 0.0f; 
    float sum3 = 0.0f; 

    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE; 

    for (int t = 0; t < num_tiles; ++t){
        // load A tile: four K elements per thread 
        #pragma unroll 
        for (int i = 0; i < COARSEN; ++i){
            int a_col = t * TTLE_SIZE + tx * COARSEN + i; 

            if(row < M && a_col < K){
                tile_A[ty][tx * COARSEN + i] = A[row * K + a_col];
            } else {
                tile_A[ty][tx * COARSEN + i] = 0.0f; 
            }
        }

        //load tile B: four columns per thread 
        int b_row = t * TILE_SIZE + ty; 

        #pragma unroll 
        for (int i = 0; i < COARSEN; ++i){
            int b_col = col + i; 

            if(b_row <  K && b_col < N){
                tile_B[ty][tx * COARSEN + i] = B[b_row * N + b_col];
            } else {
                tile_B[ty][tx * COARSEN + i] = 0.0f; 
            }
        }

        __syncthreads(); 

        //compute four output elements 
        #pragma unroll 
        for (int k = 0; k < TILE_SIZE; ++k){
            float a = tile_A[ty][k];

            sum0 += a * tile_B[k][tx * COARSEN + 0];
            sum1 += a * tile_B[k][tx * COARSEN + 1];
            sum2 += a * tile_B[k][tx * COARSEN + 2];
            sum3 += a * tile_B[k][tx * COARSEN + 3];
        }

        __syncthreads();
    }


    //sotre four output elements 
    if (row < M){
        if(col + 0 < N){
            C[row * N + col + 0] = alpha * sum0 + (beta == 0.0f ? 0.0f : beta * C[row * N + col + 0])
        }

        if (col + 1 < N) {
            C[row * N + col + 1] =
                alpha * sum1 + (beta == 0.0f ? 0.0f : beta * C[row * N + col + 1]);
        }

        if (col + 2 < N) {
            C[row * N + col + 2] =
                alpha * sum2 + (beta == 0.0f ? 0.0f : beta * C[row * N + col + 2]);
        }

        if (col + 3 < N) {
            C[row * N + col + 3] =
                alpha * sum3 + (beta == 0.0f ? 0.0f : beta * C[row * N + col + 3]);
        }

    }
}
```

Suppose we are computing four output elements: 
`C[r][c]`, `C[r][c + 1]`, `C[r][c + 2], C[r][c + 3]`

For every K position, we need: 
- `A[r][k]` 
- and four values from B: `B[k][c]`, `B[k][c + 1]`, `B[k][c + 2]`, `B[k][c + 3]`

The thread loads one A value and reuse it for four multiply-accumulate operations. 
![Register Tiling](./assets/day19/k-iteration.png)

The computation is: 
$$\begin{aligned} sum_0 &+= A[r][k] \times B[k][c] \\ sum_1 &+= A[r][k] \times B[k][c+1] \\ sum_2 &+= A[r][k] \times B[k][c+2] \\ sum_3 &+= A[r][k] \times B[k][c+3] \end{aligned}$$

We load A once and use it four times. That is data reuse. 

Registers are fast, but they are a limited hardware resource. Each thread now needs at least four accumulator registers instead of one, plus registers for pointers, indices loaded values, and intermediate computations. 

If you use too many registers: 
- fewer warps may fit on an SM 
- occupancy can decrease 
- register spilling may occur 

## Day 20: Better Thread Mapping 
In our previous implementation, we used:

```cpp
dim3 block(4, 16);
```

Each thread computed four horizontally adjacent output elements. However, this arrangement is not ideal for GPU memory coalescing. CUDA groups consecutive threads into warps, and we want neighbouring threads to access neighbouring memory addresses.

To achieve this, we can change our thread arrangement to:

```cpp
dim3 block(16, 4);
```

Now, each thread computes four vertically adjacent output elements instead of four horizontal elements. (16,4) means 16 threads along the X direction, 4 threads along Y direction. 

**Why is this better?**

- Adjacent threads have consecutive `threadIdx.x` values.
- They access consecutive columns of matrices A and B.
- This helps neighbouring threads access neighbouring memory addresses.
- Consequently, we can achieve more coalesced memory accesses.

**Key idea:** Arrange threads so that neighbouring threads access neighbouring memory locations, while each thread reuses data to compute multiple output elements.

![Register Tiling](./assets/day20/better-mapping.png)

```cpp
constexpr int TILE_SIZE = 16; 
constexpr int COARSEN = 4; 

__global__ void gemm_register_tiled(
    const float* A, 
    const float* B, 
    float* C, 
    int M, int N, int K, 
    float alpha, float beta
){
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE]; 
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x; // 0 to 15
    int ty = threadIdx.y; // 0 to 3

    //each thread owns four adjacent columns 
    int row = blockIdx.y * TILE_SIZE + ty; 
    int col = blockIdx.x * TILE_SIZE + tx * COARSEN; 

    int row_base = blockIdx.y * TILE_SIZE + ty * COARSEN; 
    int col = blockIdx.x * TILE_SIZE + tx; 

    // four register accumulators 
    float sum0 = 0.0f; 
    float sum1 = 0.0f; 
    float sum2 = 0.0f; 
    float sum3 = 0.0f; 

    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE; 

    for (int t = 0; t < num_tiles; ++t){
        // Load A tile: four rows per thread
        #pragma unroll
        for (int i = 0; i < COARSEN; ++i) {

            int a_row = row_base + i;
            int a_col = t * TILE_SIZE + tx;

            if (a_row < M && a_col < K) {
                tile_A[ty * COARSEN + i][tx] = A[a_row * K + a_col];
            } else {
                tile_A[ty * COARSEN + i][tx] = 0.0f;
            }
        }

        // Load B tile: four rows per thread
        #pragma unroll
        for (int i = 0; i < COARSEN; ++i) {

            int b_row = t * TILE_SIZE + ty * COARSEN + i;

            if (b_row < K && col < N) {
                tile_B[ty * COARSEN + i][tx] =
                    B[b_row * N + col];
            } else {
                tile_B[ty * COARSEN + i][tx] = 0.0f;
            }
        }

        __syncthreads(); 

        // Compute four output elements
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {

            float b = tile_B[k][tx];//reuse

            sum0 += tile_A[ty * COARSEN + 0][k] * b;
            sum1 += tile_A[ty * COARSEN + 1][k] * b;
            sum2 += tile_A[ty * COARSEN + 2][k] * b;
            sum3 += tile_A[ty * COARSEN + 3][k] * b;
        }

        __syncthreads();
    }


    // Store four output elements
    if (col < N) {

        if (row_base + 0 < M) {
            C[(row_base + 0) * N + col] =
                alpha * sum0 +
                (beta == 0.0f ? 0.0f : beta * C[(row_base + 0) * N + col]);
        }

        if (row_base + 1 < M) {
            C[(row_base + 1) * N + col] =
                alpha * sum1 +
                (beta == 0.0f ? 0.0f : beta * C[(row_base + 1) * N + col]);
        }

        if (row_base + 2 < M) {
            C[(row_base + 2) * N + col] =
                alpha * sum2 +
                (beta == 0.0f ? 0.0f : beta * C[(row_base + 2) * N + col]);
        }

        if (row_base + 3 < M) {
            C[(row_base + 3) * N + col] =
                alpha * sum3 +
                (beta == 0.0f ? 0.0f : beta * C[(row_base + 3) * N + col]);
        }
    }
}
```



## Day 21: GEMM Optimizations 
### Vectorized Memory Loads 
If you at the line code, below(it is from our previous kernel): 
```cpp
tile_A[ty][tx] = A[row * K + a_col];
```
It loads one `float` from global memory. A `float` occupies 4 bytes(fp32). Then imagine a thread needs to load four consecutive elements(four scalar loads): 
```cpp
float a0 = A[index + 0];
float a1 = A[index + 1];
float a2 = A[index + 2];
float a3 = A[index + 3];
```

![Vectorized Load](./assets/day21/float4.png)

So, why not instead of expressing four separate loads, we can use a vector type: 
```cpp
float4 values = *reinterpret_cast<const float4*>(&A[index]);
```

Now you can access and use: 
```cpp
values.x;
values.y;
values.z;
values.w;
```

This expresses a vector load to the compiler. When alignment and other requirements are satisfied, the compiler can generate a 128-bit global load instruction, commonly represented in NVIDIA machine code as **LDG.128** 

CUDA provides built-in vector type. 

| Type | Size | Elements |
| --- | --- | --- |
| `float` | 4 bytes | 1 |
| `float2` | 8 bytes | 2 |
| `float4` | 16 bytes | 4 |

Don't confuse vectorized load with memory coalescing. In coalescing multiple threads access neigbhoring addresses, allowing their accesss to be serviced efficiently by memory transactions. In **vectorized loading**, one thread requests multiple adjacent values in a sinlge vector memory instruction. A good kernel tries to utilized the benefit of both. 

### An important requirement 
But there is something that you must understand before implementing `float4`. A **128-bit** load is 16 bytes. Therefore the address should be aligned to a 16-byte boundary. For FP32:
$$16 \text{ bytes} = 4 \times 4 \text{ bytes}$$

So the starting address should correspond to an element index divisible by four, assuming the base pointer is suitably aligned. 

![Vectorized Load](./assets/day21/alignment.png)

### Apply this to GEMM Kernel 
To use `float4`, we need four contiguous elements in global memory per thread. If you go back to day 19, we have used `(4,16)` thread mapping, which gives each thread four adjacent K elements of A and four adjacent columns of B. 

For example: 
```cpp
int a_col = t * TILE_SIZE + tx * 4; 

float4 a = *reinterpret_cast<const float4*>(
    &A[row * K + a_col]
);
```

```cpp
int b_col = tx * 4; 

float4 b = *reinterpret_cast<const float4*>(
    &B[b_row * N + b_col]
);
```

We can then place their components into shared memory. If you notice, then `(4,16)` is convenient for these vectorized loads, as compared to `(16,4)`. This means thread mapping and vectorization must be designed together. 


## Day 22: Shared-memory bank conflicts 

When we use shared memory in CUDA kernels, we want multiple threads to access it efficiently and in parallel. However, there is an important hardware detail: **shared memory is divided into banks**. If multiple threads access different addresses(rows) belonging to the same bank, we can get a shared-memory bank conflict. 

Each **Streaming Multiprocessor (SM)** has its own **shared memory**, which is a fast, on-chip memory space shared by all threads within a thread block. But it is not implemented as one single memory unit. On NVIDIA GPUs, it is organized into **32 banks**. Each **Streaming Multiprocessor (SM)** has its own shared memory. (**total banks = 32 banks x number of SMs**). 

Each bank is an independent SRAM sub-array with its own read/write port so that up to 32 threads in a warp can ideally access 32 different banks simultaneously in a single clock cycle without waiting on each other.

![Shared Memory Layout](./assets/day22/smem-layout.png)

#### How words map to banks 
- 32-bit words are dealt round-robin: word w goes to Bank (w mod 32), Row floor (w/32). 
- Row 0 = words 0-31, Row 1 = words 32-63, and so on, so every row spans all 32 banks. 
- Byte address / 4 = word index. For example, word 32 (Bank 0, Row 1) = bytes 128 - 131

![Shared Memory Layout](./assets/day22/table.png)

- 2-way conflict: two different addresses in the same bank 
- 4-way conflict: four different addresses in the same bank 
- 32-way conflict: 32 different addresses in the same bank
- the greater the conflict, the more serialization maybe required. 


### How Threads Access Shared-Memory Banks 
When a warp executes a shared-memory instruction, its threads access shared memory according to the addresses generated by that instruction. 

Assume one block contains at least 32 threads. Each thread access: 

| Thread | Memory address | Bank |
| --- | --- | --- |
| T0 | `data[0]` | 0 |
| T1 | `data[1]` | 1 |
| T2 | `data[2]` | 2 |
| ... | ... | ... |
| T31 | `data[31]` | 31 |

Here all 32 threads access different banks. These accesses can be serviced in parallel without bank conflicts. This is called conflict-free memory-shared access. 

### Padding To Eliminate Bank Conflicts 
With `__shared__ float tile[32][32]` each row has 32 words (means 4 bytes per float), so row stride is 32. When threads in a warp read down column 0(tile[tid][0]), the word index steps by 32 from one row to the next: 

$$\text{Index}(r, c) = 32r + c \implies \text{Index}(r, 0) = 32r$$

Because $32 \bmod 32 = 0$, every row starts on Bank 0:
$$\text{Bank}(r, 0) = (32r) \bmod 32 = 0 \quad \text{for all } r$$

All 32 threads hit different words (`0, 32, 64,..., 992`) in the Bank 0, causing a 32-way bank conflict. 


If we change the declaration to `__shared__ float tile[32][33]`, we add one unused padding word at the end of every row. The logical `32 x 32` matrix stays the same, only the physical stride increases from 32 to 33. 

$$\text{Index}(r, c) = 33r + c$$

Now if we evaluate column 0 for each row r: 
$$\text{Bank}(r, 0) = (33r) \bmod 32$$

Since $33 \equiv 1 \pmod{32}$, this simplifies to:$$\text{Bank}(r, 0) = r \bmod 32$$

Each consecutive row now starts one bank further along, spreading column 0 across all 32 banks:

![Shared Memory Layout](./assets/day22/stride33.png)

### Another Solution: Swizzling 
Modern GPUs use more sophisticated layout. One other these techniques is swizzling. It changes how logical matric coordinates map to physical shared-memory addresses. 

For example, instead of storing elements using the normal row-major mapping, we can transform the mapping using a coordinate-dependent operation.



### Doubling Buffering 
--- 
If we look at the previous code loop, then it do like this: 
![Shared Memory Layout](./assets/day22/buffering.png)

Here the problem is that while you are computing tile 0, you aren't yet loading file 1. 



## Day 23: Tensor Cores and GEMM 
Instead of asking scalar CUDA cores to run thousands of individual multipy-add (**FMA**) instructions one element at a time, Tensor Cores execute **matrix multiply-accumulate(MMA)** operations on tiles in dedicated hardware: 

$$D = A \times B + C$$

They pack a whole block of multiply-adds into specialized matrix hardware. Even a single `16 x 16 x 16` matrix step represents `4096` multiply-accumulate terms conceptually, letting a warp work on a tile rather than a single scalar output. (in the image just a random matrix size is used for understanding)

![Shared Memory Layout](./assets/day23/mma.png)

Tensor Core programming uses the warp as a cooperative group. Instead of assigning one thread to one output element, the warp collectively manages matrix fragments, a logical representation of a matrix tile distributed across the threads of a warp. 

- `wmma::matrix_a`: holds tile of A 
- `wmma::matrix_b`: holds tile of B 
- `wmma::accumulator`: running output tile

For example, to declare a fragment representing a 16 x 16 matrix tile: 
```cpp
wmma::fragment<
    wmma::matrix_a, 
    16, 16, 16, 
    half, 
    wmma::row_major
> a_frag;
```

Same for B: 
```cpp
wmma::fragment<
    wmma::matrix_b, 
    16, 16, 16, 
    half, 
    wmma::row_major
> a_frag; 
```

And the output accumulator: 
```cpp
wmma::fragment<
    wmma::accumulator, 
    16, 16, 16, 
    float
> acc_frag; 
```


We are using mixed precision here: 

$\underbrace{\text{FP16} \times \text{FP16}}_{\text{Tensor Core}}$  =  $\underbrace{\text{FP32 accumulation}}_{\text{more accurate summation}}$

WMMA is a CUDA programmaing interface that lets us use Tensor Core operations without writing low-level assembly ourselves. 

```cpp
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda; 

__global__ void gemm_tensor_core(
    const half* A, 
    const half* B, 
    float * C, 
    int M, int N, int K
) {
    // one warp computes one 16 x 16 output tile 
    int row = blockIdx.y * 16; 
    int col = blockIdx.x * 16; 

    // declare matrix fragments
    wmma::fragment<
        wmma::matrix_a, 16, 16, 16,
        half, wmma::row_major
    > a_frag;

    wmma::fragment<
        wmma::matrix_b, 16, 16, 16,
        half, wmma::row_major
    > b_frag;

    wmma::fragment<
        wmma::accumulator, 16, 16, 16,
        float
    > acc_frag;

    // initialize accumulator 
    wmma::fill_fragment(acc_frag, 0.0f);

    // iterate over k dimension 
    for (int k = 0; k < K; k += 16){
        //load A and B tiles 
        wmma::load_matrix_sync(
            a_frag, 
            A + row * K + k, 
            K
        );

        wmma::load_matrix_sync(
            b_frag, 
            B + k * N + col, 
            N
        );

        // tensor core matrix multiplication 
        wmma::mma_sync(
            acc_frag, 
            a_frag, 
            b_frag, 
            acc_frag
        );

    }

    // store final fp32 values 
    wmma::store_matrix_sync(
        C + row * N + col, 
        acc_frag, 
        N, 
        wmma::mem_row_major
    );

}
```

