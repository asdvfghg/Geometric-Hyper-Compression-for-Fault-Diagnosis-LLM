import torch
from .encode import get_Try_torch, decompression_1d_torch


def decode_param_type_1(encoded_index, aux, device):
    U = aux['num_inner_list'][aux['U'].item()].to(dtype=torch.float32).to(device)
    rect_l = aux['rect_l'].to(device)
    center = aux['center_node'].to(device)
    farthest = aux['farthest_node'].to(device)
    K = aux['K'].to(device)
    original_shape = aux['original_shape']
    if_padding = aux['if_padding'].to(device)
    sqrt_n_ceil = torch.ceil(torch.sqrt(U))
    d_inner = rect_l / sqrt_n_ceil  # inner矩阵的d
    l1 = torch.sqrt(rect_l ** 2 + d_inner ** 2)
    tan_alpha = sqrt_n_ceil
    sin_alpha = rect_l / l1
    step_size = (rect_l / sin_alpha) / sqrt_n_ceil


    Try_rect_inner = get_Try_torch(tan_alpha,
                                   step_size=step_size,
                                   U=U,
                                   node_ld=(center - torch.tensor([rect_l / 2, rect_l / 2]).to(center.device)),
                                   rect_l=rect_l
                                   ).reshape([-1, 2])

    if K != 0:  # K != 0
        index_matrix = encoded_index.to(dtype=torch.int64)
        farthest_dis = torch.linalg.norm(center - farthest)
        index_class = torch.floor(index_matrix / U)  # C
        each_dis = (farthest_dis - (rect_l / 2)) / K
        dis_list = rect_l / 2 + index_class * each_dis
        factor = ((rect_l / 2) / dis_list).reshape(-1, 1)

        index_matrix = index_matrix - index_class * U
        B_star = decompression_1d_torch(index_matrix.reshape(-1, 1), Try_rect_inner)
        B_star = B_star.reshape(-1, 2)
        # center_node = torch.tile(torch.tensor([center]), (B_star.shape[0], 1))
        OB_star = B_star - center
        OC_star = OB_star / factor
        C_star = OC_star + center


    else:  # K == 0
        # index_array_i = index_array
        C_star = decompression_1d_torch(encoded_index.reshape(-1, 1), Try_rect_inner)

    decoded_tensor = C_star.flatten()
    if if_padding != 0:
        decoded_tensor = decoded_tensor[:-int(if_padding)]
    decoded_tensor = decoded_tensor.reshape(original_shape)

    return decoded_tensor


def decode_param_type_2(encoded_index, aux, device, decode_mode):
    M, N = aux['original_shape']

    if decode_mode == 'hyper_op':
        decoded_tensor = encoded_index.reshape(M, -1)

    elif decode_mode == 'standard':
        U = aux['num_inner_list'][aux['U'].item()].to(dtype=torch.float32).to(device)
        rect_l = aux['rect_l'].to(dtype=torch.float32).to(device)
        center = aux['center_node'].to(device)
        farthest = aux['farthest_node'].to(device)
        K = aux['K'].to(device)
        if_padding = aux['if_padding'].to(device)
        sqrt_n_ceil = torch.ceil(torch.sqrt(U))
        d_inner = rect_l / sqrt_n_ceil  # inner矩阵的d
        l1 = torch.sqrt(rect_l ** 2 + d_inner ** 2)
        tan_alpha = sqrt_n_ceil
        sin_alpha = rect_l / l1
        step_size = (rect_l / sin_alpha) / sqrt_n_ceil


        Try_rect_inner = get_Try_torch(tan_alpha,
                                       step_size=step_size,
                                       U=U,
                                       node_ld=center - torch.tensor([rect_l / 2, rect_l / 2]).to(center.device),
                                       rect_l=rect_l
                                       ).reshape([-1, 2])

        if K != 0:  # K != 0
            index_matrix = encoded_index.to(dtype=torch.int64)
            farthest_dis = torch.linalg.norm(center - farthest)
            index_class = torch.floor(index_matrix / U)  # C
            each_dis = (farthest_dis - (rect_l / 2)) / K
            dis_list = rect_l / 2 + index_class * each_dis
            factor = ((rect_l / 2) / dis_list).reshape(-1, 1)
            index_matrix = index_matrix - index_class * U

            B_star = decompression_1d_torch(index_matrix.reshape(-1, 1), Try_rect_inner)
            B_star = B_star.reshape(-1, 2)
            # center_node = torch.tile(torch.tensor([center]), (B_star.shape[0], 1))
            OB_star = B_star - center
            OC_star = OB_star / factor
            C_star = OC_star + center

        else:  # K == 0
            # index_array_i = index_array
            C_star = decompression_1d_torch(encoded_index.reshape(-1, 1), Try_rect_inner)

        decoded_tensor = C_star.flatten().reshape(M, -1)
        if if_padding != 0:
            # decoded_tensor = decoded_tensor[:, :-1].T
            decoded_tensor = decoded_tensor[:, :-1]
        else:
            # decoded_tensor = decoded_tensor.T
            decoded_tensor = decoded_tensor

    return decoded_tensor


def restore_from_uint8_tensor(uint8_arr, bits_per_int, pad):
    # 将uint8数组解包为二进制位
    bits = torch.bitwise_right_shift(uint8_arr.unsqueeze(-1), torch.arange(7, -1, -1, device=uint8_arr.device)) & 1
    bits = bits.flatten()  # 展平为1D数组

    # 去除填充的零
    if pad > 0:
        bits = bits[pad:]

    # 将二进制位重新分组为11位
    bits = bits.view(-1, bits_per_int)

    # 将11位二进制转换为整数
    shifts = torch.arange(bits_per_int - 1, -1, -1, device=bits.device)
    restored_arr = (bits << shifts).sum(dim=1)

    max_value = restored_arr.int().max().item()

    # 根据最大值选择最小的 uint 类型
    if max_value <= 255:
        dtype = torch.uint8  # 8 位无符号整数
    elif max_value <= 65535:
        dtype = torch.uint16  # 16 位无符号整数
    elif max_value <= 4294967295:
        dtype = torch.uint32  # 32 位无符号整数
    else:
        dtype = torch.uint64  # 64 位无符号整数

    # 将张量转换为目标 dtype
    restored_arr = restored_arr.to(dtype)

    return restored_arr
